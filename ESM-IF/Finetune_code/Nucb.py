import argparse
import copy
import time
import sys
import os
import json

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from tqdm import tqdm

from entmax import sparsemax
from collections import Counter
from torch.utils.data import WeightedRandomSampler

import esm
from esm.inverse_folding.util import CoordBatchConverter
from esm.inverse_folding.util import load_structure, extract_coords_from_structure
from esm.inverse_folding.gvp_transformer import ESMIFFiLM
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from utils import set_seed, make_logger, ensure_output_paths
from dataset import ESMIFPreferenceDataset, collate_fn
from model_utils import prepare_input, forward_logits, disable_dropout
from train_utils import build_optimizer, build_scheduler, save_checkpoint, load_checkpoint, save_config, EarlyStopping
from reference_precompute import load_logits_pt
from flip2_utils import build_preference_pairs_from_batch, build_preference_pairs_from_batch_cat, build_upsampled_dataset,ImineReductaseDataset, ESMIFCEDataset,get_coords_and_sequence,sppo_collate_fn,ce_collate_fn, preference_accuracy,build_random_recombinant_pairs
from flip2_utils import PositiveSequencePoolTopQuantile,RecombinantNegativePool,add_coord_noise,PositiveSequencePool,load_esm_index, load_pair_esm_embeddings, collated_batch_to_rows




# -------------------------
# Loss Functions
# -------------------------
# =========================================================
# CE LOSS
# =========================================================
def ce_obj(logits_w, target_w, residue_mask):
    # Compute masked token-level CE 
    ce_per_tok = F.cross_entropy(logits_w.transpose(1, 2), target_w, reduction="none")
    loss = (ce_per_tok * residue_mask).sum() / residue_mask.sum() # there shouldn't be any sequences without resdiue
    metrics = {"ce_loss": loss.detach()}
    return loss, metrics



# =========================================================
# SPPO LOSS 
# =========================================================
def sppo_obj(logp_w, logp_l, logp_ref_w, logp_ref_l, beta):
    # SPPO objective: (β(logp_w - logp_ref_w))^2 + (β(logp_l - logp_ref_l))^2
    a = beta * (logp_w - logp_ref_w)
    b = beta * (logp_l - logp_ref_l)
    loss = ((a-0.5)**2 + (b+0.5)**2).mean()
    metrics = {"sppo_loss": loss.detach(), "a": a.detach(), "b": b.detach()}
    return loss, metrics
    

def preference_loss(policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps, loss_name, beta, alpha, ce_inputs = None, reference_free=False): 
    
    # CE + Masked_Loss
    
    if loss_name in ('sppo', 'mask_sppo'):
        loss, metrics = sppo_obj(policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps, beta)
    
    else:
        raise ValueError(f"Unknown loss_name: {loss_name}") 
    
    metrics.update({"logp_w": policy_chosen_logps.detach(), "logp_l": policy_rejected_logps.detach(), "logp_ref_w": reference_chosen_logps.detach(), "logp_ref_l": reference_rejected_logps.detach()}) 
    
    # rewards metrics
    chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps).detach()

    metrics.update({
        "rewards/chosen": chosen_rewards.detach(),
        "rewards/rejected": rejected_rewards.detach(),
        "rewards/margin": (chosen_rewards - rejected_rewards).detach(),
        "rewards/chosen>rejected": (chosen_rewards > rejected_rewards).float().detach()
    }) # (loss, rewards: [0]), (a, b, logps: [B]) (torch.float32)

    return loss, metrics



def get_batch_logps(logits, labels, average_log_prob=False, mask=None):
    assert logits.shape[:-1] == labels.shape
    
    if mask is None:
        mask = torch.ones_like(labels) # no mask, all residues accounted
    mask = mask.to(dtype=logits.dtype, device=logits.device)
    
    per_token_logps = torch.gather(logits.log_softmax(-1), dim=2, index=labels.unsqueeze(2)).squeeze(2)

    per_token_logps = (per_token_logps * mask).sum(-1)

    if average_log_prob:
        per_token_logps =  per_token_logps / mask.sum(-1).clamp(min=1)
    
    return per_token_logps


def forward_policy(model, coords, positive_seqs, negative_seqs, alphabet, batch_converter, device,esm_pos=None,esm_neg=None,):
    logits_w, target_w, pad_mask_w = forward_logits(model, coords, positive_seqs, alphabet, batch_converter, device,esm_emb=esm_pos,) # [B, V, L] [B, L]
    logits_l, target_l, pad_mask_l = forward_logits(model, coords, negative_seqs, alphabet, batch_converter, device,esm_emb=esm_neg,) # [B, V, L] [B, L]

    assert torch.equal(pad_mask_w, pad_mask_l), "Padding masks should be same for pos/neg for same batch"

    return {
        "logits_w": logits_w, "logits_l": logits_l,
        "target_w": target_w, "target_l": target_l,
        "pad_mask": pad_mask_w,
    }


# =========================================================
# CORE BATCH FUNCTION
# =========================================================
def get_ce_metrics(
    model,
    batch,
    alphabet,
    batch_converter,
    device,
):
    coords = batch["coords"]
    sequences = batch["positives"]

    logits, target, pad_mask = forward_logits(
        model,
        coords,
        sequences,
        alphabet,
        batch_converter,
        device,    
        
    )

    logits = logits.transpose(1, 2)

    residue_mask = (~pad_mask).float()

    ce_loss, metrics = ce_obj(
        logits,
        target,
        residue_mask,
    )

    return ce_loss, metrics

def get_sppo_metrics(
    policy_model,
    reference_model,
    pairs,
    sppo_coords,
    loss_config,
    ref_mode,
    ref_path,
    alphabet,
    batch_converter,
    device,
    coord_noise_std=0.0,
    esm_pos=None,
    esm_neg=None,
):
    if len(pairs) == 0:
        raise ValueError("get_sppo_metrics received zero pairs")

    positive_seqs = [p["pos_sequence"] for p in pairs]
    negative_seqs = [p["neg_sequence"] for p in pairs]

    coords = [sppo_coords] * len(pairs)
    coords = add_coord_noise(coords, coord_noise_std)

    # -------------------------
    # Forward
    # -------------------------
    pol = forward_policy(
        policy_model,
        coords,
        positive_seqs,
        negative_seqs,
        alphabet,
        batch_converter,
        device,
        esm_pos=esm_pos,
        esm_neg=esm_neg,
    )

    with torch.no_grad():
        ref = forward_policy(
            reference_model,
            coords,
            positive_seqs,
            negative_seqs,
            alphabet,
            batch_converter,
            device,
            esm_pos=esm_pos,
            esm_neg=esm_neg,
        )

        ref = {
            "logits_w": ref["logits_w"].detach(),
            "logits_l": ref["logits_l"].detach(),
        }

    # [B, V, L] -> [B, L, V]
    for k in ("logits_w", "logits_l"):
        pol[k] = pol[k].transpose(1, 2)
        ref[k] = ref[k].transpose(1, 2)

    logit_target_dict = {
        "w": (pol["logits_w"], pol["target_w"]),
        "l": (pol["logits_l"], pol["target_l"]),
        "ref_w": (ref["logits_w"], pol["target_w"]),
        "ref_l": (ref["logits_l"], pol["target_l"]),
    }

    # -------------------------
    # Masks
    # -------------------------
    residue_mask = (~pol["pad_mask"]).long()

    critical_mask = (
        (pol["target_w"] != pol["target_l"]).long()
        * residue_mask
    )

    full_mask = residue_mask

    # -------------------------
    # Full-sequence log-probs
    # -------------------------
    full_logp_w = get_batch_logps(
        pol["logits_w"],
        pol["target_w"],
        average_log_prob=True,
        mask=full_mask,
    )

    full_logp_l = get_batch_logps(
        pol["logits_l"],
        pol["target_l"],
        average_log_prob=True,
        mask=full_mask,
    )

    full_ref_logp_w = get_batch_logps(
        ref["logits_w"],
        pol["target_w"],
        average_log_prob=True,
        mask=full_mask,
    )

    full_ref_logp_l = get_batch_logps(
        ref["logits_l"],
        pol["target_l"],
        average_log_prob=True,
        mask=full_mask,
    )

    # -------------------------
    # Critical-residue log-probs
    # -------------------------
    critical_logp_w = get_batch_logps(
        pol["logits_w"],
        pol["target_w"],
        average_log_prob=True,
        mask=critical_mask,
    )

    critical_logp_l = get_batch_logps(
        pol["logits_l"],
        pol["target_l"],
        average_log_prob=True,
        mask=critical_mask,
    )

    critical_ref_logp_w = get_batch_logps(
        ref["logits_w"],
        pol["target_w"],
        average_log_prob=True,
        mask=critical_mask,
    )

    critical_ref_logp_l = get_batch_logps(
        ref["logits_l"],
        pol["target_l"],
        average_log_prob=True,
        mask=critical_mask,
    )

    # SPPO loss: critical residues or full sequence, per loss_config
    # -------------------------
    use_critical = str(loss_config.get("name", "mask_sppo")).startswith("mask")

    if use_critical:
        loss, metrics = preference_loss(
            critical_logp_w,
            critical_logp_l,
            critical_ref_logp_w,
            critical_ref_logp_l,
            loss_name="mask_sppo",
            beta=loss_config["beta"],
            alpha=loss_config["alpha"],
            ce_inputs=None,
            reference_free=(ref_mode == "none"),
        )
    else:
        loss, metrics = preference_loss(
            full_logp_w,
            full_logp_l,
            full_ref_logp_w,
            full_ref_logp_l,
            loss_name="sppo",
            beta=loss_config["beta"],
            alpha=loss_config["alpha"],
            ce_inputs=None,
            reference_free=(ref_mode == "none"),
        )

    # -------------------------
    # Accuracies
    # -------------------------
    full_acc, full_correct = preference_accuracy(
        full_logp_w,
        full_logp_l,
    )

    critical_acc, critical_correct = preference_accuracy(
        critical_logp_w,
        critical_logp_l,
    )

    ref_full_acc, ref_full_correct = preference_accuracy(
        full_ref_logp_w,
        full_ref_logp_l,
    )

    ref_critical_acc, ref_critical_correct = preference_accuracy(
        critical_ref_logp_w,
        critical_ref_logp_l,
    )

    # -------------------------
    # Add metrics
    # -------------------------
    metrics.update({
        "policy_full_accuracy": full_acc.detach(),
        "policy_full_correct": full_correct.detach(),
        "policy_full_margin": (full_logp_w - full_logp_l).mean().detach(),

        "policy_critical_accuracy": critical_acc.detach(),
        "policy_critical_correct": critical_correct.detach(),
        "policy_critical_margin": (critical_logp_w - critical_logp_l).mean().detach(),

        "ref_full_accuracy": ref_full_acc.detach(),
        "ref_full_correct": ref_full_correct.detach(),
        "ref_full_margin": (full_ref_logp_w - full_ref_logp_l).mean().detach(),

        "ref_critical_accuracy": ref_critical_acc.detach(),
        "ref_critical_correct": ref_critical_correct.detach(),
        "ref_critical_margin": (critical_ref_logp_w - critical_ref_logp_l).mean().detach(),
    })

    return loss, metrics
# -------------------------
# Main
# -------------------------
def main(args):

    run_config = vars(args).copy()
    save_config(args.save_dir, run_config)

    set_seed(args.seed)

    log, log_f = make_logger(args.log_file)

    device = args.device if torch.cuda.is_available() else "cpu"

    loss_config = {
        "name": args.loss_name,
        "beta": args.beta,
        "alpha": args.alpha,
        "avg": args.loss_avg,
    }

    # ============================================================
    # DATASETS
    # ============================================================

    # SPPO dataset
    train_sppo_ds = ImineReductaseDataset(
    args.sppo_csv,
    split="train"
)

    val_sppo_ds = ImineReductaseDataset(
        args.sppo_csv,
        split="valid"
    )

    # CE dataset
    train_ce_ds = ESMIFCEDataset(
        args.ce_train_pdb_paths,
        args.ce_train_csv,
    )

    real_neg_pool = RecombinantNegativePool(
        args.real_negative_csv
    )

    positive_pool = PositiveSequencePool(
        args.sppo_csv,
        threshold=args.positive_threshold,
    )
    # positive_pool = PositiveSequencePoolTopQuantile(csv_file=args.sppo_csv, top_fraction=0.05,)


    log(f"SPPO train size: {len(train_sppo_ds)}")
    log(f"SPPO valid size: {len(val_sppo_ds)}")
    log(f"CE train size: {len(train_ce_ds)}")

    if len(train_sppo_ds) == 0:
        raise ValueError("Empty SPPO train dataset")
    if len(val_sppo_ds) == 0:
        raise ValueError("Empty SPPO valid dataset")
    if len(train_ce_ds) == 0:
        raise ValueError("Empty CE train dataset")


    

    # ---- Class-balanced sampling ------------------------------------------
    # Each row is drawn with probability inversely proportional to its class
    # frequency, so every category contributes equally. Re-drawn every epoch,
    # so the duplicates differ between epochs.
    train_targets = train_sppo_ds.df["target"].astype(float).tolist()
    counts = Counter(train_targets)
    n_max = max(counts.values())

    train_sampler = WeightedRandomSampler(
    weights=[1.0 / counts[t] for t in train_targets],
    num_samples=len(train_sppo_ds),      # was n_max * len(counts)
    replacement=True,
    )   

    log(f"Class-balanced sampling | counts: {dict(sorted(counts.items()))} | "f"samples/epoch={len(train_sppo_ds)} | "f"~{len(train_sppo_ds) // len(counts)} per class")

    train_sppo_loader = DataLoader(
        train_sppo_ds,
        batch_size=args.sppo_batch_size,
        sampler=train_sampler,          # replaces shuffle=True
        num_workers=args.num_workers,
        collate_fn=sppo_collate_fn,
        pin_memory=device.startswith("cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    
    

    val_sppo_loader = DataLoader(
        val_sppo_ds,
        batch_size=args.sppo_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=sppo_collate_fn,
        pin_memory=device.startswith("cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    train_ce_loader = DataLoader(
        train_ce_ds,
        batch_size=args.ce_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=ce_collate_fn,
        pin_memory=device.startswith("cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    train_ce_iter = iter(train_ce_loader)

    # ============================================================
    # MODEL
    # ============================================================

    model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
    if args.use_esm_film:
        model = ESMIFFiLM(
            base_model=model,
            esm_dim=1280,
            use_esm_film=True,
            esm_film_type="mlp",
            dropout=0.1,
        )

    model.to(device)

    ref_model = copy.deepcopy(model)
    ref_model.eval().to(device)

    for p in ref_model.parameters():
        p.requires_grad_(False)

    if args.disable_dropout:
        disable_dropout(model)
        disable_dropout(ref_model)

    batch_converter = CoordBatchConverter(alphabet)
    # ---------- Load SPPO structure ---------
    sppo_coords, sppo_native_seq = get_coords_and_sequence(
        args.sppo_pdb_path,
        args.sppo_chain_id,
    )

    log(f"Loaded SPPO structure: {args.sppo_pdb_path}, chain={args.sppo_chain_id}")
    log(f"SPPO native length: {len(sppo_native_seq)}")

    # ============================================================
    # ESM INDEX (load once, reused by train and validation)
    # ============================================================
    esm_index = None
    if args.use_esm_film:
        if args.esm_index_csv is None:
            raise ValueError("--use_esm_film requires --esm_index_csv")
        esm_index = load_esm_index(args.esm_index_csv)
        k = next(iter(esm_index))
        log(f"[INFO] Loaded ESM index: {len(esm_index)} entries | "
            f"example key: {str(k)[:40]!r}")

    # ============================================================
    # OPTIMIZER
    # ============================================================

    optimizer = build_optimizer(
        model,
        args.optimizer,
        args.lr,
        args.adam_betas,
        args.adam_epsilon,
        args.adam_weight_decay,
        film_gate_lr=args.film_gate_lr if args.use_esm_film else None,
    )

    for i, group in enumerate(optimizer.param_groups):
        log(
            f"Optimizer group {i}: "
            f"lr={group['lr']}"
        )


    scheduler = build_scheduler(
        optimizer,
        args.lr,
        args.scheduler,
        args.scheduler_kwargs,
    )

    earlystopper = (
        EarlyStopping(args.patience, args.min_delta)
        if args.early_stopping
        else None
    )

    # ============================================================
    # CHECKPOINT
    # ============================================================

    start_epoch = 0
    best_val_loss = float("inf")
    best_val_acc = -float("inf")
    if args.resume:
        checkpoint_epoch, _, _ = load_checkpoint(
            args.resume,
            model,
            optimizer,
            scheduler,
            earlystopper,
            log=log,
        )

        start_epoch = checkpoint_epoch + 1

    train_total_loss_sum = 0.0
    train_sppo_loss_sum = 0.0
    train_ce_loss_sum = 0.0
    train_full_acc_sum = 0.0
    train_critical_acc_sum = 0.0
    train_ref_full_acc_sum = 0.0
    train_ref_critical_acc_sum = 0.0
    train_ref_full_margin_sum = 0.0
    train_ref_critical_margin_sum = 0.0
    train_sppo_pairs_sum = 0
    train_ce_samples_sum = 0
    train_steps = 0

    initial_film_gate = None

    if args.use_esm_film:
        initial_film_gate = model.film_gate.detach().item()

    # ============================================================
    # TRAINING
    # ============================================================

    for epoch in range(start_epoch, args.epochs):

        model.train()
        train_start = time.time()

        train_loss = 0.0

        train_total_loss_sum = 0.0
        train_sppo_loss_sum = 0.0
        train_ce_loss_sum = 0.0

        train_policy_full_acc_sum = 0.0
        train_policy_critical_acc_sum = 0.0
        train_policy_full_margin_sum = 0.0
        train_policy_critical_margin_sum = 0.0

        train_ref_full_acc_sum = 0.0
        train_ref_critical_acc_sum = 0.0
        train_ref_full_margin_sum = 0.0
        train_ref_critical_margin_sum = 0.0

        train_sppo_pairs_sum = 0
        train_ce_samples_sum = 0
        train_steps = 0

        train_ce_iter = iter(train_ce_loader)

        pbar = tqdm(
            train_sppo_loader,
            desc=f"Epoch {epoch} [Train]",
            leave=False,
        )

        for sppo_batch in pbar:

            # -------------------------
            # Get CE batch
            # -------------------------
            while True:
                try:
                    ce_batch = next(train_ce_iter)
                except StopIteration:
                    train_ce_iter = iter(train_ce_loader)
                    ce_batch = next(train_ce_iter)

                if ce_batch is not None:
                    break

            # -------------------------
            # Build SPPO pairs on the fly
            # -------------------------
            target_gap_pairs = build_preference_pairs_from_batch_cat(
                collated_batch_to_rows(sppo_batch),
                max_pairs=args.on_the_fly_pairs,
            )
            
            

            random_real_neg_pairs = build_random_recombinant_pairs(
                positive_pool,
                real_neg_pool,
                max_pairs=args.random_real_pairs,
            )

            pairs = target_gap_pairs + random_real_neg_pairs

            if len(pairs) == 0:
                continue

            esm_pos = esm_neg = None
            if args.use_esm_film:
                esm_pos, esm_neg = load_pair_esm_embeddings(pairs, esm_index, device)

            # -------------------------
            # SPPO loss
            # -------------------------
            sppo_loss, sppo_metrics = get_sppo_metrics(
                model,
                ref_model,
                pairs,
                sppo_coords,
                loss_config,
                args.ref_mode,
                args.train_ref_path,
                alphabet,
                batch_converter,
                device,
                esm_pos=esm_pos,
                esm_neg=esm_neg,
            )

            # -------------------------
            # CE loss
            # -------------------------
            ce_loss, ce_metrics = get_ce_metrics(
                model,
                ce_batch,
                alphabet,
                batch_converter,
                device,
            )

            # -------------------------
            # Combined loss
            # -------------------------
            loss = sppo_loss + args.alpha * ce_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if scheduler is not None and args.scheduler == "inverse_sqrt":
                scheduler.step()

            # -------------------------
            # Batch stats
            # -------------------------
            num_sppo_pairs = len(pairs)
            num_ce_samples = len(ce_batch["positives"])

            train_total_loss_sum += loss.item()
            train_sppo_loss_sum += sppo_loss.item()
            train_ce_loss_sum += ce_loss.item()

            train_policy_full_acc_sum += sppo_metrics["policy_full_accuracy"].item()
            train_policy_critical_acc_sum += sppo_metrics["policy_critical_accuracy"].item()
            train_policy_full_margin_sum += sppo_metrics["policy_full_margin"].item()
            train_policy_critical_margin_sum += sppo_metrics["policy_critical_margin"].item()

            train_ref_full_acc_sum += sppo_metrics["ref_full_accuracy"].item()
            train_ref_critical_acc_sum += sppo_metrics["ref_critical_accuracy"].item()
            train_ref_full_margin_sum += sppo_metrics["ref_full_margin"].item()
            train_ref_critical_margin_sum += sppo_metrics["ref_critical_margin"].item()

            train_sppo_pairs_sum += num_sppo_pairs
            train_ce_samples_sum += num_ce_samples
            train_steps += 1

            train_loss += loss.item()

            # -------------------------
            # Batch log
            # -------------------------
            log(
                f"[Train][Epoch {epoch}][Batch {train_steps}] "
                f"sppo_pairs={num_sppo_pairs} | "
                f"ce_samples={num_ce_samples} | "
                f"total_loss={loss.item():.4f} | "
                f"sppo_loss={sppo_loss.item():.4f} | "
                f"ce_loss={ce_loss.item():.4f} | "
                f"policy_full_acc={sppo_metrics['policy_full_accuracy'].item():.4f} | "
                f"policy_critical_acc={sppo_metrics['policy_critical_accuracy'].item():.4f} | "
                f"policy_full_margin={sppo_metrics['policy_full_margin'].item():.4f} | "
                f"policy_critical_margin={sppo_metrics['policy_critical_margin'].item():.4f} | "
                f"ref_full_acc={sppo_metrics['ref_full_accuracy'].item():.4f} | "
                f"ref_critical_acc={sppo_metrics['ref_critical_accuracy'].item():.4f} | "
                f"ref_full_margin={sppo_metrics['ref_full_margin'].item():.4f} | "
                f"ref_critical_margin={sppo_metrics['ref_critical_margin'].item():.4f}"
            )

        pbar.close()

        if scheduler is not None and args.scheduler == "step":
            scheduler.step()

        train_loss = train_loss / max(train_steps, 1)

        train_elapsed = time.strftime(
            "%H:%M:%S",
            time.gmtime(time.time() - train_start),
        )

        # -------------------------
        # Epoch-level train log
        # -------------------------
        log(
            f"[Train Epoch {epoch}] "
            f"avg_sppo_pairs={train_sppo_pairs_sum / max(train_steps, 1):.2f} | "
            f"avg_ce_samples={train_ce_samples_sum / max(train_steps, 1):.2f} | "
            f"avg_total_loss={train_total_loss_sum / max(train_steps, 1):.4f} | "
            f"avg_sppo_loss={train_sppo_loss_sum / max(train_steps, 1):.4f} | "
            f"avg_ce_loss={train_ce_loss_sum / max(train_steps, 1):.4f} | "
            f"policy_full_acc={train_policy_full_acc_sum / max(train_steps, 1):.4f} | "
            f"policy_critical_acc={train_policy_critical_acc_sum / max(train_steps, 1):.4f} | "
            f"policy_full_margin={train_policy_full_margin_sum / max(train_steps, 1):.4f} | "
            f"policy_critical_margin={train_policy_critical_margin_sum / max(train_steps, 1):.4f} | "
            f"ref_full_acc={train_ref_full_acc_sum / max(train_steps, 1):.4f} | "
            f"ref_critical_acc={train_ref_critical_acc_sum / max(train_steps, 1):.4f} | "
            f"ref_full_margin={train_ref_full_margin_sum / max(train_steps, 1):.4f} | "
            f"ref_critical_margin={train_ref_critical_margin_sum / max(train_steps, 1):.4f} | "
            f"train_time={train_elapsed}"
        )

        # =====================================================
        # VALIDATION
        # =====================================================

        model.eval()
        val_start = time.time()

        val_loss = 0.0
        val_sppo_loss_sum = 0.0

        val_policy_full_acc_sum = 0.0
        val_policy_critical_acc_sum = 0.0
        val_policy_full_margin_sum = 0.0
        val_policy_critical_margin_sum = 0.0

        val_ref_full_acc_sum = 0.0
        val_ref_critical_acc_sum = 0.0
        val_ref_full_margin_sum = 0.0
        val_ref_critical_margin_sum = 0.0

        val_sppo_pairs_sum = 0
        val_steps = 0

        with torch.no_grad():

            for val_sppo_batch in val_sppo_loader:
                pairs = build_preference_pairs_from_batch_cat(
                                collated_batch_to_rows(val_sppo_batch),
                                max_pairs=args.on_the_fly_pairs,
                            )

                if len(pairs) == 0:
                    continue

                # -------------------------------------------------
                # Load ESM embeddings for validation pairs
                # -------------------------------------------------
                esm_pos = None
                esm_neg = None

                if args.use_esm_film:
                    esm_pos, esm_neg = load_pair_esm_embeddings(
                        pairs,
                        esm_index,
                        device,
                    )

                # -------------------------------------------------
                # SPPO validation
                # -------------------------------------------------
                loss, metrics = get_sppo_metrics(
                    model,
                    ref_model,
                    pairs,
                    sppo_coords,
                    loss_config,
                    args.ref_mode,
                    args.valid_ref_path,
                    alphabet,
                    batch_converter,
                    device,
                    esm_pos=esm_pos,
                    esm_neg=esm_neg,
                )

                val_loss += loss.item()
                val_sppo_loss_sum += loss.item()

                val_policy_full_acc_sum += metrics["policy_full_accuracy"].item()
                val_policy_critical_acc_sum += metrics["policy_critical_accuracy"].item()
                val_policy_full_margin_sum += metrics["policy_full_margin"].item()
                val_policy_critical_margin_sum += metrics["policy_critical_margin"].item()

                val_ref_full_acc_sum += metrics["ref_full_accuracy"].item()
                val_ref_critical_acc_sum += metrics["ref_critical_accuracy"].item()
                val_ref_full_margin_sum += metrics["ref_full_margin"].item()
                val_ref_critical_margin_sum += metrics["ref_critical_margin"].item()

                val_sppo_pairs_sum += len(pairs)
                val_steps += 1

        val_loss = val_sppo_loss_sum / max(val_steps, 1)
        val_policy_critical_acc = (
            val_policy_critical_acc_sum / max(val_steps, 1)
        )

        val_policy_full_acc = (
            val_policy_full_acc_sum / max(val_steps, 1)
        )
        val_elapsed = time.strftime(
            "%H:%M:%S",
            time.gmtime(time.time() - val_start),
        )

        log(
            f"[Val Epoch {epoch}] "
            f"avg_sppo_pairs={val_sppo_pairs_sum / max(val_steps, 1):.2f} | "
            f"avg_sppo_loss={val_sppo_loss_sum / max(val_steps, 1):.4f} | "
            f"policy_full_acc={val_policy_full_acc_sum / max(val_steps, 1):.4f} | "
            f"policy_critical_acc={val_policy_critical_acc_sum / max(val_steps, 1):.4f} | "
            f"policy_full_margin={val_policy_full_margin_sum / max(val_steps, 1):.4f} | "
            f"policy_critical_margin={val_policy_critical_margin_sum / max(val_steps, 1):.4f} | "
            f"ref_full_acc={val_ref_full_acc_sum / max(val_steps, 1):.4f} | "
            f"ref_critical_acc={val_ref_critical_acc_sum / max(val_steps, 1):.4f} | "
            f"ref_full_margin={val_ref_full_margin_sum / max(val_steps, 1):.4f} | "
            f"ref_critical_margin={val_ref_critical_margin_sum / max(val_steps, 1):.4f} | "
            f"val_time={val_elapsed}"
        )

        if scheduler is not None and args.scheduler == "plateau":
            scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        log(
            f"Epoch {epoch:03d} | "
            f"train loss={train_loss:.4f} | "
            f"val loss={val_loss:.4f} | "
            f"train_time={train_elapsed} | "
            f"val_time={val_elapsed} | "
            f"learning rate={current_lr}"
        )
        if args.use_esm_film:
            current_gate = model.film_gate.detach().item()
            current_gate_sigmoid = torch.sigmoid(
                model.film_gate.detach()
            ).item()

            gate_change = current_gate - initial_film_gate

            log(
                f"[FiLM] "
                f"gate_raw={current_gate:.6f} | "
                f"gate_sigmoid={current_gate_sigmoid:.6f} | "
                f"gate_change={gate_change:+.6f}"
            )
        # =====================================================
        # EARLY STOPPING
        # =====================================================

        if args.early_stopping:

            earlystopper(val_loss)

            if earlystopper.early_stop:

                log(f"Early stopping at epoch {epoch}")

                save_checkpoint(
                    model,
                    optimizer,
                    epoch,
                    val_loss,
                    args.save_dir,
                    scheduler=scheduler,
                    earlystopper=earlystopper,
                    config=run_config,
                    log=log,
                )

                break
        # =====================================================
        # SAVE (based on validation accuracy)
        # =====================================================

        if val_policy_critical_acc > best_val_acc:

            best_val_acc = val_policy_critical_acc

            if args.save_best:

                # normal checkpoint with epoch info
                save_checkpoint(
                    model,
                    optimizer,
                    epoch,
                    val_loss,
                    args.save_dir,
                    scheduler=scheduler,
                    earlystopper=earlystopper,
                    config=run_config,
                    log=log,
                )

                # separate best.pt
                best_path = os.path.join(
                    args.save_dir,
                    "best.pt"
                )

                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": (
                            scheduler.state_dict()
                            if scheduler is not None
                            else None
                        ),
                        "val_loss": val_loss,
                        "best_val_accuracy": best_val_acc,
                        "policy_full_accuracy": val_policy_full_acc,
                        "policy_critical_accuracy": val_policy_critical_acc,
                        "config": run_config,
                    },
                    best_path,
                )

                log(
                    f"[INFO] 🏆 New best model | "
                    f"critical_acc={best_val_acc:.4f} | "
                    f"full_acc={val_policy_full_acc:.4f} | "
                    f"saved={best_path}"
                )


        elif (
            args.save_every
            and (epoch + 1) % args.save_every == 0
        ):

            save_checkpoint(
                model,
                optimizer,
                epoch,
                val_loss,
                args.save_dir,
                scheduler=scheduler,
                earlystopper=earlystopper,
                config=run_config,
                log=log,
            )


        log("")
        

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Finetune ESM-IF with Preference Dataset")

    # Core training args
    parser.add_argument("--epochs", type=int, default=40, help="Number of epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--disable_dropout", action="store_true", help="Disable dropout during training (Recommended for DPO/SPPO stability)")
    
    # loss
    parser.add_argument("--loss_name", type=str, choices=["dpo","sppo", "mask_sppo", "mask_dpo", "combi_mask_sppo", "sparsemax_dpo", "ce"], default="dpo")
    parser.add_argument("--beta", type=float, default=0.05, help="DPO/SPPO Beta")
    parser.add_argument("--alpha", type=float, default=0.5, help="Combi Loss Scaling factor")
    parser.add_argument("--loss_avg", action="store_true", default=False, help="Use averaged loss")

    # Optimizer
    parser.add_argument("--optimizer", type=str, choices=["adam", "adamw"], default="adamw", help="Optimizer type")
    parser.add_argument("--adam_betas", type=float, nargs=2, default=(0.9, 0.98), help="Betas for the optimizer (default: 0.9 0.98)")
    parser.add_argument("--adam_epsilon", type=float, default=1e-8, help="Epsilon for the optimizer (default: 1e-8)")
    parser.add_argument("--adam_weight_decay", type=float, default=0.1, help="Weight decay (AdamW decay term)")

    # learning rate & scheduler
    parser.add_argument("--lr", type=float, default=1.0e-07, help="Initial Learning rate")
    parser.add_argument("--scheduler", type=str, choices=["inverse_sqrt", "step", "plateau", "constant"], default="constant", help="Learning rate scheduler type")
    parser.add_argument("--scheduler_kwargs", type=str, default="{}", help="JSON string for scheduler kwargs") # inverse sqrt: warmup_steps, peak_lr | step: step_size, gamma | plateau: mode, factor, patience, lr

    # Reference options
    parser.add_argument("--ref_mode", type=str, choices=["model","precomputed", "none"], default="precomputed", help="Use 'model' or 'precomputed' for reference model")
    parser.add_argument("--train_ref_path", type=str, default="", help="Path to train reference CSV Folder")
    parser.add_argument("--valid_ref_path", type=str, default="", help="Path to valid reference CSV")
    
    # Data paths
    parser.add_argument("--ce_train_pdb_paths", nargs="+", required=True, help="One or more directories containing Train PDB samples")
    parser.add_argument("--ce_train_csv", type=str, required=True, help="CSV containing Train Sequence_ID, GT_Sequence, and Neg_seq_{i}")
    parser.add_argument("--sppo_csv", type=str, required=True, help="CSV containing SPPO preference data with columns: sequence, target, set (train/valid), validation (bool)")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--device", type=str, required=True, help="cuda, cpu, or cuda:<index>")

    # Early stopping
    parser.add_argument("--early_stopping", action="store_true", default=False, help="Enable early stopping")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (epochs)")
    parser.add_argument("--min_delta", type=float, default=0.0, help="Minimum improvement to reset patience")

    # ---- Model I/O ----
    parser.add_argument("--save_dir", type=str, default="./checkpoints", help="Where to save checkpoints")
    parser.add_argument("--save_every", type=int, default=5, help="Save checkpoint every N epochs")
    parser.add_argument("--save_best", action="store_true", default=False, help="Save best checkpoint by val loss")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")

    # ---- Logging ----
    parser.add_argument("--sample_seq", nargs="*", default=[], help="Sequence IDs to log (space-separated). e.g. --sample_seq 5nai_A 2or8_A")
    parser.add_argument("--log_file", type=str, default="./inference/logs", help="Log file path")
    parser.add_argument("--sppo_pdb_path", type=str, required=True)
    parser.add_argument("--sppo_chain_id", type=str, default="B")
    parser.add_argument("--pair_threshold", type=float, default=0.1, help="Minimum target difference for valid preference pair")
    parser.add_argument("--sppo_batch_size", type=int, default=16, help="Batch size for SPPO training")
    parser.add_argument("--ce_batch_size", type=int, default=16, help="Batch size for CE training")
    parser.add_argument("--on_the_fly_pairs",type=int,default=12,help="Maximum number of preference pairs generated per minibatch")
    parser.add_argument("--real_negative_csv", type=str,required=True)

    parser.add_argument("--random_real_pairs", type=int, default=3, )

    parser.add_argument("--positive_threshold", type=float, default=0.5,)
    parser.add_argument("--coord_noise_std", type=float, default=0.0,help="Gaussian coordinate noise std added during training only")
    parser.add_argument("--use_esm_film",action="store_true",help="Enable ESM-conditioned FiLM",)
    parser.add_argument("--esm_index_csv",type=str,default=None,help="CSV mapping sequences to ESM embedding .pt files",)
    parser.add_argument("--film_gate_lr",type=float,default=5e-3,)
    args = parser.parse_args()

    main(args)