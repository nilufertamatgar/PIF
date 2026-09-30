import argparse
import os
import math
import pandas as pd
import copy
import time
import logging
from tqdm import tqdm   
from datetime import datetime
import glob 
import random
import torch
import torch.nn.functional as F
from torch import nn
import numpy as np
import csv
from itertools import combinations
from collections import defaultdict
import json, time, os, sys, glob
import shutil
import warnings
import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader
import queue
import copy
import torch.nn as nn
import torch.nn.functional as F
import random
import os.path
import subprocess
import os
import random
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import logging
from concurrent.futures import ProcessPoolExecutor




from utils import worker_init_fn, get_pdbs, loader_pdb, build_training_clusters, PDB_dataset, StructureDataset, StructureLoader
from model_utils_classifi import featurize, loss_smoothed,loss_nll, get_std_opt, ProteinMPNN
from transformers import get_linear_schedule_with_warmup
from model_utils import NegativeSequencePool, PositiveSequencePool, build_random_real_pairs, load_pair_esm_embeddings,load_esm_index, get_film_gate_values
from model_utils import load_single_esm, ActivityRelevance,CategoricalRelevance, seqs_to_S, sppo_loss_per_pair,compute_pair_metrics_batched
     



def make_batch_from_pdb(pdb_id, visible_chains=[], masked_chains=[], seq_override=None, data_path=None):
    """
    Returns a list of dict.
    """
    batch_dict = {}
   
    if "_" in pdb_id:
        pdb_base, chain = pdb_id.split("_")
    else:
        pdb_base = pdb_id
        chain = None

    masked_chains = [chain]
    

    batch_dict['num_of_chains'] = 1
    batch_dict['visible_list'] = visible_chains
    batch_dict['masked_list'] = masked_chains

    # Load chain-specific file
    chain_file = os.path.join(data_path, f"{pdb_base}_{chain}.pt")
    chain_data = torch.load(chain_file)

    # Sequence handling
    seq = chain_data['seq']
    if seq_override is not None:
        seq = seq_override

    # Extract backbone atoms
    xyz = chain_data['xyz']
   
    coords_chain = {
        f'N_chain_{chain}': xyz[:,0,:],
        f'CA_chain_{chain}': xyz[:,1,:],
        f'C_chain_{chain}': xyz[:,2,:],
        f'O_chain_{chain}': xyz[:,3,:]
    }
    batch_dict[f'coords_chain_{chain}'] = coords_chain
    batch_dict[f'seq_chain_{chain}'] = seq
    batch_dict["seq"] = seq
    batch_dict["pdb_id"] = pdb_base

    return [batch_dict]


def cross_entropy_loss(S, log_probs, mask):
    
    B, L, V = log_probs.size()

    loss_per_residue = F.nll_loss(log_probs.view(-1, V),S.view(-1),reduction='none').view(B, L)

    # Mean loss over all residues
    loss = torch.sum(loss_per_residue*mask, dim=1)/(torch.sum(mask, dim=1)+1e-8)
    loss = loss.mean()
    
    return loss


def preference_sppo_loss(logp_pos,logp_neg,logp_ref_pos,logp_ref_neg,S_pos,S_neg,mask,beta,):
    return mask_sppo_loss(logp_pos,logp_neg,logp_ref_pos,logp_ref_neg,S_pos,S_neg,mask,beta,)


def ce_nll_loss(S,logp_all,mask,):
    return cross_entropy_loss(S, logp_all, mask)

def add_backbone_noise_to_X(X, noise_std):
    if noise_std is None or noise_std <= 0:
        return X

    noise = torch.randn_like(X) * noise_std
    return X + noise


def model_log_prob_per_res(model, X, S, mask, chain_M, residue_idx, chain_encoding_all, esm_emb=None):
    log_probs_all, class_logits = model(X, S, mask, chain_M, residue_idx, chain_encoding_all, esm_emb=esm_emb)
    logp_seq = log_probs_all.gather(-1, S.unsqueeze(-1)).squeeze(-1)  # [B, L]
    return logp_seq, log_probs_all, class_logits

def parse_boolish(value):
    if isinstance(value, bool):
        return value

    value = str(value).strip().lower()

    return value in {"true","1","yes","y","t",}


def build_upsampled_dataset(all_rows):
    """
    Balance categories by upsampling every category up to the size of the
    largest one, via sampling with replacement. Returns a new list of rows
    where each category has N_max entries (duplicates allowed).
    """
    if len(all_rows) < 2:
        return list(all_rows)

    # group rows by category
    class_to_rows = defaultdict(list)
    for row in all_rows:
        class_to_rows[float(row["target"])].append(row)

    # largest category size
    n_max = max(len(rows) for rows in class_to_rows.values())

    upsampled = []
    for cat, rows in class_to_rows.items():
        if len(rows) == n_max:
            # largest category: keep as-is
            upsampled.extend(rows)
        else:
            # smaller category: sample WITH replacement up to n_max
            upsampled.extend(random.choices(rows, k=n_max))

    random.shuffle(upsampled)
    return upsampled

def build_proteinmpnn_preference_pairs_from_batch_cat(batch_rows,max_pairs=None,relevance=None,):
    if len(batch_rows) < 2:
        return []

    # group row indices by category
    class_to_indices = defaultdict(list)
    for idx, row in enumerate(batch_rows):
        class_to_indices[float(row["target"])].append(idx)

    distinct_classes = sorted(class_to_indices.keys())
    if len(distinct_classes) < 2:
        return []

    # enumerate all valid cross-category (i, j) index pairs
    valid_pair_indices = []
    for cat_a, cat_b in combinations(distinct_classes, 2):
        for i in class_to_indices[cat_a]:
            for j in class_to_indices[cat_b]:
                valid_pair_indices.append((i, j))

    if len(valid_pair_indices) == 0:
        return []

    random.shuffle(valid_pair_indices)

    if max_pairs is None:
        max_pairs = len(batch_rows)

    def _seq_id(row):
        return row.get("sequence_id", row["sequence"])

    def _pdb_id(row):
        return row.get("pdb_id", "NA")

    paired_items = []
    seen = set()

    for i, j in valid_pair_indices:
        if len(paired_items) >= max_pairs:
            break

        row_i = batch_rows[i]
        row_j = batch_rows[j]

        if float(row_i["target"]) > float(row_j["target"]):
            pos_row, neg_row = row_i, row_j
        else:
            pos_row, neg_row = row_j, row_i

        if int(pos_row["target"]) == 1 and int(neg_row["target"]) == 0:
            continue


        pos_id = _seq_id(pos_row)
        neg_id = _seq_id(neg_row)


        # distinct within this minibatch
        key = frozenset((pos_id, neg_id))
        if key in seen:
            continue
        seen.add(key)

        # Both members come from the measured training set, so the negative
        # gets a real percentile rather than r_j = 0.
        if relevance is not None:
            w, r_pos, r_neg = relevance.pair_weight(
                float(pos_row["target"]), float(neg_row["target"]),
                neg_is_active=True,
            )
        else:
            w, r_pos, r_neg = 1.0, float("nan"), float("nan")

        paired_items.append(
            {
                "pair_id": f"{pos_id}__vs__{neg_id}",
                "pdb_id": _pdb_id(pos_row),
                "pos_sequence": pos_row["sequence"],
                "neg_sequence": neg_row["sequence"],
                "pos_target": float(pos_row["target"]),
                "neg_target": float(neg_row["target"]),
                "target_gap": abs(float(pos_row["target"]) - float(neg_row["target"])),
                "pos_sequence_id": pos_id,
                "neg_sequence_id": neg_id,
                "neg_source": "on_the_fly",
                "r_pos": r_pos,
                "r_neg": r_neg,
                "pair_weight": w,
                "class_label":     int(pos_row["target"]),  
                "neg_class_label": int(neg_row["target"]),  
            }
        )

    return paired_items

def safe_pearson(xs, ys):
    if len(xs) < 2:
        return float("nan")
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])



def dataframe_to_flip2_rows(df, pdb_id):
    rows = []

    for i, row in df.iterrows():
        seq = str(row["sequence"]).strip()
        if not seq:
            continue

        rows.append({
            "sequence_id": str(row["sequence_id"]) if "sequence_id" in df.columns else str(i),
            "pdb_id": pdb_id,
            "sequence": seq,
            "target": float(row["target"]),
        })

    return rows

def evaluate_flip2_preference_loader(
    model,
    ref_model,
    flip2_val_rows,
    device,
    args,
    logger=None,
    esm_index=None,
    esm_wt=None,
    relevance=None,
    backbone=None,
):
    """Validation over on-the-fly preference pairs.

    backbone: dict of cached featurize outputs for the shared single-chain
    structure -- keys X, mask, chain_M, residue_idx, chain_encoding_all, L.
    """
    if backbone is None:
        raise ValueError("evaluate_flip2_preference_loader requires the cached backbone")

    model.eval()
    ref_model.eval()

    X_bb = backbone["X"]
    mask_bb = backbone["mask"]
    chain_M_bb = backbone["chain_M"]
    residue_idx_bb = backbone["residue_idx"]
    chain_enc_bb = backbone["chain_encoding_all"]
    L_bb = backbone["L"]

    total_pairs = 0
    skipped_zero_pair_batches = 0
    total_sppo_loss = 0.0
    policy_full_correct = 0.0
    ref_full_correct = 0.0
    policy_critical_correct = 0.0
    ref_critical_correct = 0.0
    policy_full_margin_sum = 0.0
    ref_full_margin_sum = 0.0
    policy_critical_margin_sum = 0.0
    ref_critical_margin_sum = 0.0
    target_gaps = []
    policy_full_margins = []
    ref_full_margins = []
    policy_critical_margins = []
    ref_critical_margins = []

    num_eval_steps = max(1, len(flip2_val_rows) // args.flip2_minibatch_size)

    with torch.no_grad():
        for _ in range(num_eval_steps):

            minibatch_rows = random.sample(flip2_val_rows,k=min(args.flip2_minibatch_size, len(flip2_val_rows)),)

            pair_items = build_proteinmpnn_preference_pairs_from_batch_cat(minibatch_rows,max_pairs=args.flip2_minibatch_size,relevance=None,)

            if len(pair_items) == 0:
                skipped_zero_pair_batches += 1
                continue

            B = len(pair_items)
            pos_seqs = [p["pos_sequence"] for p in pair_items]
            neg_seqs = [p["neg_sequence"] for p in pair_items]

            X = X_bb.repeat(B, 1, 1, 1)
            mask = mask_bb.repeat(B, 1)
            chain_M = chain_M_bb.repeat(B, 1)
            residue_idx = residue_idx_bb.repeat(B, 1)
            chain_encoding_all = chain_enc_bb.repeat(B, 1)

            S_pos = seqs_to_S(pos_seqs, L_bb, device)
            S_neg = seqs_to_S(neg_seqs, L_bb, device)

            mask_for_loss = chain_M * mask
            X_noisy = add_backbone_noise_to_X(X, args.flip2_backbone_noise)

            esm_pos_b = None
            esm_neg_b = None

            if args.use_esm_film:
                if esm_index is None:
                    raise ValueError(
                        "args.use_esm_film=True but esm_index is None in validation"
                    )

                esm_pos_b, esm_neg_b = load_pair_esm_embeddings(pair_items,esm_index,device,)

                if args.esm_wt_relative:
                    if esm_wt is None:
                        raise ValueError(
                            "esm_wt_relative=True but esm_wt was not passed to validation"
                        )
                    if esm_wt.shape[1] != esm_pos_b.shape[1]:
                        raise ValueError(
                            f"WT/pair length mismatch (val): "
                            f"WT L={esm_wt.shape[1]} vs pair L={esm_pos_b.shape[1]}"
                        )
                    esm_pos_b = esm_pos_b - esm_wt
                    esm_neg_b = esm_neg_b - esm_wt

            logp_pos, _,class_logits_pos = model_log_prob_per_res(model, X_noisy, S_pos, mask, chain_M,residue_idx, chain_encoding_all, esm_emb=esm_pos_b,)

            logp_neg, _,class_logits_neg = model_log_prob_per_res(model, X_noisy, S_neg, mask, chain_M, residue_idx, chain_encoding_all, esm_emb=esm_neg_b,)
                

            logp_ref_pos, _, _ = model_log_prob_per_res(ref_model, X_noisy, S_pos, mask, chain_M,residue_idx, chain_encoding_all, esm_emb=esm_pos_b,)

            logp_ref_neg, _,_ = model_log_prob_per_res(ref_model, X_noisy, S_neg, mask, chain_M,residue_idx, chain_encoding_all, esm_emb=esm_neg_b,)

        
            per_pair_loss = sppo_loss_per_pair(logp_pos, logp_neg, logp_ref_pos, logp_ref_neg,S_pos, S_neg, mask_for_loss,beta=args.beta,loss_name=args.loss_name,)



            mb = compute_pair_metrics_batched(logp_pos, logp_neg, logp_ref_pos, logp_ref_neg,S_pos, S_neg, mask_for_loss,)

            total_sppo_loss += float(per_pair_loss.sum().item())
            total_pairs += B

            policy_full_correct += float(mb["policy_full_correct"].sum())
            ref_full_correct += float(mb["ref_full_correct"].sum())
            policy_critical_correct += float(mb["policy_critical_correct"].sum())
            ref_critical_correct += float(mb["ref_critical_correct"].sum())

            policy_full_margin_sum += float(mb["policy_full_margin"].sum())
            ref_full_margin_sum += float(mb["ref_full_margin"].sum())
            policy_critical_margin_sum += float(mb["policy_critical_margin"].sum())
            ref_critical_margin_sum += float(mb["ref_critical_margin"].sum())

            target_gaps.extend(p["target_gap"] for p in pair_items)
            policy_full_margins.extend(mb["policy_full_margin"].tolist())
            ref_full_margins.extend(mb["ref_full_margin"].tolist())
            policy_critical_margins.extend(mb["policy_critical_margin"].tolist())
            ref_critical_margins.extend(mb["ref_critical_margin"].tolist())

    denom = max(total_pairs, 1)

    metrics = {
        "val_pairs": total_pairs,
        "val_skipped_zero_pair_batches": skipped_zero_pair_batches,
        "val_sppo_loss": total_sppo_loss / denom,

        "val_policy_full_accuracy": policy_full_correct / denom,
        "val_ref_full_accuracy": ref_full_correct / denom,
        "val_policy_critical_accuracy": policy_critical_correct / denom,
        "val_ref_critical_accuracy": ref_critical_correct / denom,

        "val_policy_full_margin": policy_full_margin_sum / denom,
        "val_ref_full_margin": ref_full_margin_sum / denom,
        "val_policy_critical_margin": policy_critical_margin_sum / denom,
        "val_ref_critical_margin": ref_critical_margin_sum / denom,

        "val_full_margin_improvement":(policy_full_margin_sum - ref_full_margin_sum) / denom,
        "val_critical_margin_improvement": (policy_critical_margin_sum - ref_critical_margin_sum) / denom,

        "val_policy_full_pearson": safe_pearson(target_gaps, policy_full_margins),
        "val_ref_full_pearson": safe_pearson(target_gaps, ref_full_margins),
        "val_policy_critical_pearson": safe_pearson(target_gaps, policy_critical_margins),
        "val_ref_critical_pearson": safe_pearson(target_gaps, ref_critical_margins),
    }

    return metrics

class CategoricalRelevance:
    """Relevance for ordinal activity classes (e.g. 0, 1, 2, 3).

        r_i  = max(0, (y_i - tau_level) / (max_level - tau_level))
        r_j  = 0                                for inactive samples
        w_ij = (r_i - r_j) * (1 + alpha * r_i)  only when r_i > r_j, else 0
    """

    def __init__(self, levels, tau=1.0, alpha=2.0):
        self.levels = sorted(float(v) for v in levels)
        if len(self.levels) < 2:
            raise ValueError("CategoricalRelevance needs at least 2 distinct levels")
        self.max_level = self.levels[-1]
        self.tau = float(tau)
        if self.tau >= self.max_level:
            raise ValueError(
                f"tau={self.tau} must be below max_level={self.max_level}"
            )
        self.alpha = float(alpha)

    def relevance(self, y, is_active=True):
        if not is_active:
            return 0.0
        y = float(y)
        if y <= self.tau:
            return 0.0
        return (y - self.tau) / (self.max_level - self.tau)

    def pair_weight(self, pos_target, neg_target, neg_is_active=True):
        """Returns (w_ij, r_pos, r_neg). w_ij == 0 means the pair is dropped."""
        r_i = self.relevance(pos_target, is_active=True)
        r_j = self.relevance(neg_target, is_active=neg_is_active)
        if r_i <= r_j:
            return 0.0, r_i, r_j
        return (r_i - r_j) * (1.0 + self.alpha * r_i), r_i, r_j

class ActivityRelevance:
    """Top-focused activity relevance and pairwise weights.

        q_i   = F_train(y_i)                      empirical CDF over active train targets
        r_i   = max(0, (q_i - tau) / (1 - tau))   0 below the tau percentile
        r_j   = 0                                 for inactive samples
        w_ij  = (r_i - r_j) * (1 + alpha * r_i)   only when r_i > r_j, else 0
    """

    def __init__(self, train_targets, tau=0.5, alpha=2.0):
        t = np.asarray(train_targets, dtype=np.float64)
        t = t[np.isfinite(t)]
        if len(t) == 0:
            raise ValueError("ActivityRelevance: no finite training targets")

        self.sorted_targets = np.sort(t)
        self.n = len(self.sorted_targets)
        self.tau = float(tau)
        self.alpha = float(alpha)

    def percentile(self, y):
        """Fraction of active training targets <= y."""
        return float(np.searchsorted(self.sorted_targets, float(y), side="right")) / self.n

    def relevance(self, y, is_active=True):
        if not is_active:
            return 0.0
        q = self.percentile(y)
        return max(0.0, (q - self.tau) / (1.0 - self.tau))

    def pair_weight(self, pos_target, neg_target, neg_is_active=True):
        """Returns (w_ij, r_pos, r_neg). w_ij == 0 means the pair is dropped."""
        r_i = self.relevance(pos_target, is_active=True)
        r_j = self.relevance(neg_target, is_active=neg_is_active)

        if r_i <= r_j:
            return 0.0, r_i, r_j

        return (r_i - r_j) * (1.0 + self.alpha * r_i), r_i, r_j

def main(args):
     
   

    log_dir = os.path.join(args.path_for_outputs, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    dpo_csv_path = args.csv_path_train  # or hardcode path if needed
    dpo_df = pd.read_csv(dpo_csv_path)

    if "set" in dpo_df.columns and "validation" in dpo_df.columns:

        val_mask = dpo_df["validation"].apply(parse_boolish)
        set_col = dpo_df["set"].astype(str).str.lower()

        flip2_train_df = dpo_df[(set_col == "train") & (~val_mask)].copy()
        flip2_val_df = dpo_df[(set_col == "train") & (val_mask)].copy()
    elif "split" in dpo_df.columns:
        split_col = dpo_df["split"].astype(str).str.lower()
        flip2_train_df = dpo_df[split_col == "train"].copy()
        flip2_val_df = dpo_df[split_col.isin(["validation", "valid", "val"])].copy()
    else:
        raise ValueError(
            "CSV must contain either columns: sequence,set,validation,target "
            "or columns: sequence,target,split"
        )
    flip2_train_rows = dataframe_to_flip2_rows(flip2_train_df, args.flip2_pdb_id,)
    flip2_val_rows = dataframe_to_flip2_rows(flip2_val_df,args.flip2_pdb_id,)
    # build the balanced dataset a single time
    flip2_train_rows_balanced = build_upsampled_dataset(flip2_train_rows)
    flip2_val_rows_balanced   = build_upsampled_dataset(flip2_val_rows)   # optional for val
    positive_pool = PositiveSequencePool(csv_file=args.positive_pool_csv,positive_threshold=args.positive_threshold,)
    negative_pool = NegativeSequencePool(csv_file=args.real_negative_csv)    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    logger.info(f"Loaded Flip2 rows for on-the-fly pairs: {len(flip2_train_rows_balanced)}")
    logger.info("=" * 60)
    logger.info("TRAINING ARGUMENTS:")
    logger.info("=" * 60)
    for arg, value in sorted(vars(args).items()):
        logger.info(f"  {arg}: {value}")
    logger.info("=" * 60)

    ce_df = pd.read_csv(args.ce_csv_path_train)
    
    scaler = torch.cuda.amp.GradScaler()
     
    device = torch.device("cuda:0" if (torch.cuda.is_available()) else "cpu")

    base_folder = time.strftime(args.path_for_outputs, time.localtime())

    if base_folder[-1] != '/':
        base_folder += '/'
    if not os.path.exists(base_folder):
        os.makedirs(base_folder)
    subfolders = ['model_weights']
    for subfolder in subfolders:
        if not os.path.exists(base_folder + subfolder):
            os.makedirs(base_folder + subfolder)

    PATH = args.previous_checkpoint
    
   
    relevance = None
    if args.use_activity_weighting:
        relevance = CategoricalRelevance(flip2_train_df["target"].astype(float).values,tau=args.relevance_tau,alpha=args.relevance_alpha,)
        # what fraction of the training set clears tau?
        r_all = [relevance.relevance(y) for y in flip2_train_df["target"]]
        n_pos_r = sum(1 for r in r_all if r > 0)
        logger.info(
            f"CategoricalRelevance | tau={args.relevance_tau} alpha={args.relevance_alpha} | "
            f"n_train={len(r_all)} | r>0: {n_pos_r} ({100*n_pos_r/len(r_all):.1f}%) | "
            f"max r={max(r_all):.4f}"
        )
    esm_index = None

    if args.use_esm_film:
        if args.esm_index_csv is None:
            raise ValueError("--use_esm_film requires --esm_index_csv")

        esm_index = load_esm_index(args.esm_index_csv)
        logger.info(f"Loaded ESM embedding index: {len(esm_index)} sequences")

    esm_wt = None
    if args.use_esm_film and args.esm_wt_relative:
        wt_raw = torch.load(args.wt_esm_path, map_location="cpu")
        if isinstance(wt_raw, dict):
            # some .pt files wrap the tensor; grab the first tensor value
            wt_raw = next(v for v in wt_raw.values() if torch.is_tensor(v))
        wt_raw = wt_raw.float()
        if wt_raw.dim() == 2:                 # [L, 1280] -> [1, L, 1280]
            wt_raw = wt_raw.unsqueeze(0)
        esm_wt = wt_raw.to(device).detach()
        logger.info(f"Loaded WT ESM embedding: shape={tuple(esm_wt.shape)} "f"from {args.wt_esm_path}")

    model = ProteinMPNN(
        node_features=args.hidden_dim,
        edge_features=args.hidden_dim,
        hidden_dim=args.hidden_dim,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_encoder_layers,
        k_neighbors=args.num_neighbors,
        dropout=args.dropout,
        augment_eps=args.backbone_noise,
        esm_dim=args.esm_dim if args.use_esm_film else None,
        esm_film_type=args.esm_film_type,
        num_classes = args.num_classes,
    )
    model.to(device)

    base_lr = 1e-5
    gate_lr = args.gate_lr  # recommended: 1e-4 to 1e-3

    vanilla_path = "/dapustor/nilufer/ProteinMPNN/vanilla_model_weights/v_48_020.pt"

    logger.info(f"Loading vanilla checkpoint from: {vanilla_path}")
    checkpoint = torch.load(vanilla_path, map_location="cpu")

    missing, unexpected = model.load_state_dict(checkpoint["model_state_dict"],strict=False,)

    logger.info(f"Missing keys: {missing}")
    logger.info(f"Unexpected keys: {unexpected}")

    
    m = model.module if hasattr(model, "module") else model
    prev_film_params = {}

    if hasattr(m, "esm_film"):
        for name, p in m.esm_film.named_parameters():
            prev_film_params[name] = p.detach().cpu().clone()

    ref_model = copy.deepcopy(model)

    try:
        ref_model = ref_model.to(device)
    except Exception:
        # ensure module is on device (for DataParallel)
        if hasattr(ref_model, 'module'):
            ref_model.module.to(device)
        else:
            ref_model.to(device)

    for param in ref_model.parameters():
        param.requires_grad = False
    ref_model.eval()

    
    if PATH:
        checkpoint = torch.load(PATH, map_location="cpu")
        print(f"Loaded checkpoint keys: {checkpoint.keys()}")

        # Load model weights
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
            print("Loaded model_state_dict from checkpoint.")
        else:
            model.load_state_dict(checkpoint)  # direct load if it’s a plain state_dict
            print("Loaded checkpoint as plain state_dict.")

        # Initialize training state manually
        total_step = 0
        epoch = 0
    else:
        print("No checkpoint provided, starting fresh.")
        total_step = 0
        epoch = 0


    gate_params = []
    other_params = []

    for name, p in m.named_parameters():
        if name == "film_gate":
            gate_params.append(p)
        else:
            other_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": base_lr, "weight_decay": 0.01},
            {"params": gate_params, "lr": gate_lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.98),
        eps=1e-9,
    )

    logger.info(f"Optimizer LR setup | base_lr={base_lr} | gate_lr={gate_lr}")
    with ProcessPoolExecutor(max_workers=4) as executor:
        
        steps_per_epoch = math.ceil(len(flip2_train_rows_balanced) / args.flip2_minibatch_size)        

        num_training_steps = max(1, args.num_epochs * steps_per_epoch)
        num_warmup_steps = int(0.1 * num_training_steps)

        scheduler = get_linear_schedule_with_warmup(optimizer,num_warmup_steps=num_warmup_steps,num_training_steps=num_training_steps)

    

        reload_c = 0 
        steps_per_epoch = math.ceil(len(flip2_train_rows_balanced) / args.flip2_minibatch_size)        
        best_val_score = float("-inf")

        # All pairs share one backbone, so featurize once and reuse.
        _ref_batch = make_batch_from_pdb(args.flip2_pdb_id, visible_chains=[], masked_chains=[],seq_override=None, data_path=args.train_pos_seq_coord_path,)
        (X_bb, S_bb, mask_bb, _len_bb, chain_M_bb,residue_idx_bb, _self_bb, chain_enc_bb) = featurize(_ref_batch, device)

        L_bb = S_bb.shape[1]
        n_chains = int(chain_enc_bb.max().item())
        if n_chains != 1:
            raise ValueError(
                f"Batched path assumes a single chain; {args.flip2_pdb_id} has "
                f"{n_chains}. featurize shuffles chain order per call, so direct "
                f"S construction would misalign."
            )
        logger.info(f"Cached backbone: L={L_bb}, chains={n_chains}")

        backbone = {
        "X": X_bb,
        "mask": mask_bb,
        "chain_M": chain_M_bb,
        "residue_idx": residue_idx_bb,
        "chain_encoding_all": chain_enc_bb,
        "L": L_bb,
        }

        logger.info(f"Cached backbone: L={L_bb}, chains={n_chains}")

        for e in range(args.num_epochs):
            results_train_per_epoch = []  # For training
            results_valid_per_epoch = []
            t0 = time.time()
            e = epoch + e

            model.train()
            epoch_loss = 0.0 
            progress_bar = range(steps_per_epoch)
            train_sum, train_weights = 0., 0.
            train_critic_site_count = 0.
            train_critic_site_weights = 0.
            epoch_sppo_loss_sum = 0.0
            epoch_ce_loss_sum = 0.0
            epoch_cls_loss_sum = 0.0
            epoch_total_loss_sum = 0.0
            epoch_policy_full_correct = 0.0
            epoch_ref_full_correct = 0.0
            epoch_policy_critical_correct = 0.0
            epoch_ref_critical_correct = 0.0
            epoch_policy_full_margin_sum = 0.0
            epoch_ref_full_margin_sum = 0.0
            epoch_policy_critical_margin_sum = 0.0
            epoch_ref_critical_margin_sum = 0.0
            epoch_target_gaps = []
            epoch_policy_full_margins = []
            epoch_ref_full_margins = []
            epoch_policy_critical_margins = []
            epoch_ref_critical_margins = []
            epoch_pair_count = 0
            epoch_weight_sum = 0.0
            epoch_active_pairs = 0

            for step in progress_bar:
                optimizer.zero_grad()           
                onthefly_pair_items = []
                attempts = 0
                max_attempts = 100

                while len(onthefly_pair_items) == 0 and attempts < max_attempts:
                    attempts += 1
                    minibatch_rows = random.sample(flip2_train_rows_balanced,k=min(args.flip2_minibatch_size, len(flip2_train_rows_balanced)),)
                    onthefly_pair_items = build_proteinmpnn_preference_pairs_from_batch_cat(
                        minibatch_rows,
                        max_pairs=args.onthefly_pairs_per_step,
                        relevance=relevance
                    )

                if len(onthefly_pair_items) == 0:
                    raise RuntimeError(
                        f"No valid pairs after {max_attempts} minibatch attempts — "
                        f"check that the balanced set spans at least two categories."
                    )
                

                real_pair_items = build_random_real_pairs(
                    positive_pool=positive_pool,
                    negative_pool=negative_pool,
                    num_real_pairs=args.real_pairs_per_step,
                    pdb_id=args.flip2_pdb_id,
                    relevance=relevance
                )
                
                pair_items = onthefly_pair_items + real_pair_items
                random.shuffle(pair_items)
                esm_pos = None
                esm_neg = None

                if args.use_esm_film:
                    esm_pos, esm_neg = load_pair_esm_embeddings(
                        pair_items,
                        esm_index,
                        device,
                    )
                
                batch_sppo_loss = 0.0
                batch_critical_correct = 0.0
                batch_pair_count = 0
                batch_policy_full_correct = 0.0
                batch_ref_full_correct = 0.0
                batch_policy_critical_correct = 0.0
                batch_ref_critical_correct = 0.0
                batch_policy_full_margin_sum = 0.0
                batch_ref_full_margin_sum = 0.0
                batch_policy_critical_margin_sum = 0.0
                batch_ref_critical_margin_sum = 0.0
                batch_target_gaps = []
                batch_policy_full_margins = []
                batch_ref_full_margins = []
                batch_policy_critical_margins = []
                batch_ref_critical_margins = []
                batch_weight_sum = 0.0
                batch_active_pairs = 0

                source_metrics = {}

                B = len(pair_items)
                pos_seqs = [p["pos_sequence"] for p in pair_items]
                neg_seqs = [p["neg_sequence"] for p in pair_items]

                # All pairs share one backbone, so reuse the cached features
                # and vary only the sequence tensors.
                X = X_bb.repeat(B, 1, 1, 1)
                mask = mask_bb.repeat(B, 1)
                chain_M = chain_M_bb.repeat(B, 1)
                residue_idx = residue_idx_bb.repeat(B, 1)
                chain_encoding_all = chain_enc_bb.repeat(B, 1)

                S_pos = seqs_to_S(pos_seqs, L_bb, device)
                S_neg = seqs_to_S(neg_seqs, L_bb, device)

                mask_for_loss = chain_M * mask
                X_flip2_noisy = add_backbone_noise_to_X(X, args.flip2_backbone_noise)

                esm_pos_b = None
                esm_neg_b = None

                if args.use_esm_film:
                    esm_pos_b = esm_pos
                    esm_neg_b = esm_neg

                    if args.esm_wt_relative:
                        if esm_wt.shape[1] != esm_pos_b.shape[1]:
                            raise ValueError(
                                f"WT/pair length mismatch: "
                                f"WT L={esm_wt.shape[1]} vs pair L={esm_pos_b.shape[1]}"
                            )
                        esm_pos_b = esm_pos_b - esm_wt
                        esm_neg_b = esm_neg_b - esm_wt

                # Four forward passes for the whole batch, instead of 4 per pair.
                logp_pos, _,class_logits_pos = model_log_prob_per_res(model, X_flip2_noisy, S_pos, mask, chain_M,residue_idx, chain_encoding_all, esm_emb=esm_pos_b,)

                logp_neg, _,class_logits_neg = model_log_prob_per_res(model, X_flip2_noisy, S_neg, mask, chain_M,residue_idx, chain_encoding_all, esm_emb=esm_neg_b,)

                with torch.no_grad():
                    logp_ref_pos, _, _ = model_log_prob_per_res(ref_model, X_flip2_noisy, S_pos, mask, chain_M,residue_idx, chain_encoding_all, esm_emb=esm_pos_b,)

                    logp_ref_neg, _, _ = model_log_prob_per_res(ref_model, X_flip2_noisy, S_neg, mask, chain_M,residue_idx, chain_encoding_all, esm_emb=esm_neg_b,)

                per_pair_loss = sppo_loss_per_pair(logp_pos, logp_neg, logp_ref_pos, logp_ref_neg,S_pos, S_neg, mask_for_loss,beta=args.beta,loss_name=args.loss_name,)
                # classification labels from pair_items
                class_labels_pos = torch.tensor([pair["class_label"] for pair in pair_items],dtype=torch.long,device=device,)  # [B]

                class_labels_neg = torch.tensor([pair["neg_class_label"] for pair in pair_items],dtype=torch.long,device=device,)  # [B]

                # classification loss — average over pos and neg
                cls_loss = (F.cross_entropy(class_logits_pos, class_labels_pos) + F.cross_entropy(class_logits_neg, class_labels_neg)) / 2.0

                mb = compute_pair_metrics_batched(logp_pos, logp_neg, logp_ref_pos, logp_ref_neg,S_pos, S_neg, mask_for_loss,)

                # WEIGHTED: activity-aware pair weights (all 1.0 when weighting is off)
                weights = torch.tensor([float(p.get("pair_weight", 1.0)) for p in pair_items],device=per_pair_loss.device,dtype=per_pair_loss.dtype,)

                batch_pair_count = B
                batch_weight_sum = float(weights.sum().item())
                batch_active_pairs = int((weights > 0).sum().item())

                # WEIGHTED: normalise by the weight sum so the loss stays on the
                # same scale as the unweighted version (all w = 1 -> plain mean).
                if batch_weight_sum > 1e-8:
                    sppo_loss = (weights * per_pair_loss).sum() / weights.sum()
                else:
                    # Every pair scored w = 0, so the weighted sum is 0 and dividing
                    # would give NaN, which would poison the model on backward().
                    logger.warning(
                        f"All {B} pairs had weight 0 at epoch={e+1} step={step+1} "
                        f"(relevance_tau={getattr(args, 'relevance_tau', None)} may be too high); "
                        f"falling back to the unweighted mean"
                    )
                    sppo_loss = per_pair_loss.mean()

                crit_mask_b = (S_pos != S_neg).float() * mask_for_loss

                batch_critical_correct = float(((logp_pos * crit_mask_b).sum(dim=1)> (logp_neg * crit_mask_b).sum(dim=1)).float().sum().item())

                for pair_idx, pair in enumerate(pair_items):
                    m = {key: float(val[pair_idx]) for key, val in mb.items()}
                    pair_w = float(weights[pair_idx].item())
                    src = pair.get("neg_source", "on_the_fly")

                    if src not in source_metrics:
                        source_metrics[src] = {
                            "count": 0,
                            "weight_sum": 0.0,
                            "active": 0,
                            "policy_full_correct": 0.0,
                            "ref_full_correct": 0.0,
                            "policy_critical_correct": 0.0,
                            "ref_critical_correct": 0.0,
                            "policy_full_margin_sum": 0.0,
                            "ref_full_margin_sum": 0.0,
                            "policy_critical_margin_sum": 0.0,
                            "ref_critical_margin_sum": 0.0,
                        }

                    sm = source_metrics[src]
                    sm["count"] += 1
                    sm["weight_sum"] += pair_w
                    sm["active"] += int(pair_w > 0)
                    sm["policy_full_correct"] += m["policy_full_correct"]
                    sm["ref_full_correct"] += m["ref_full_correct"]
                    sm["policy_critical_correct"] += m["policy_critical_correct"]
                    sm["ref_critical_correct"] += m["ref_critical_correct"]
                    sm["policy_full_margin_sum"] += m["policy_full_margin"]
                    sm["ref_full_margin_sum"] += m["ref_full_margin"]
                    sm["policy_critical_margin_sum"] += m["policy_critical_margin"]
                    sm["ref_critical_margin_sum"] += m["ref_critical_margin"]

                    batch_policy_full_correct += m["policy_full_correct"]
                    batch_ref_full_correct += m["ref_full_correct"]
                    batch_policy_critical_correct += m["policy_critical_correct"]
                    batch_ref_critical_correct += m["ref_critical_correct"]
                    batch_policy_full_margin_sum += m["policy_full_margin"]
                    batch_ref_full_margin_sum += m["ref_full_margin"]
                    batch_policy_critical_margin_sum += m["policy_critical_margin"]
                    batch_ref_critical_margin_sum += m["ref_critical_margin"]

                    batch_target_gaps.append(pair["target_gap"])
                    batch_policy_full_margins.append(m["policy_full_margin"])
                    batch_ref_full_margins.append(m["ref_full_margin"])
                    batch_policy_critical_margins.append(m["policy_critical_margin"])
                    batch_ref_critical_margins.append(m["ref_critical_margin"])

                    epoch_policy_full_correct += m["policy_full_correct"]
                    epoch_ref_full_correct += m["ref_full_correct"]
                    epoch_policy_critical_correct += m["policy_critical_correct"]
                    epoch_ref_critical_correct += m["ref_critical_correct"]
                    epoch_policy_full_margin_sum += m["policy_full_margin"]
                    epoch_ref_full_margin_sum += m["ref_full_margin"]
                    epoch_policy_critical_margin_sum += m["policy_critical_margin"]
                    epoch_ref_critical_margin_sum += m["ref_critical_margin"]

                    epoch_target_gaps.append(pair["target_gap"])
                    epoch_policy_full_margins.append(m["policy_full_margin"])
                    epoch_ref_full_margins.append(m["ref_full_margin"])
                    epoch_policy_critical_margins.append(m["policy_critical_margin"])
                    epoch_ref_critical_margins.append(m["ref_critical_margin"])

                    epoch_weight_sum += pair_w
                    epoch_active_pairs += int(pair_w > 0)
                    epoch_pair_count += 1

                batch_denom = max(batch_pair_count, 1)

                batch_metrics = {
                    "policy_full_accuracy": batch_policy_full_correct / batch_denom,
                    "ref_full_accuracy": batch_ref_full_correct / batch_denom,
                    "policy_critical_accuracy": batch_policy_critical_correct / batch_denom,
                    "ref_critical_accuracy": batch_ref_critical_correct / batch_denom,

                    "policy_full_margin": batch_policy_full_margin_sum / batch_denom,
                    "ref_full_margin": batch_ref_full_margin_sum / batch_denom,
                    "policy_critical_margin": batch_policy_critical_margin_sum / batch_denom,
                    "ref_critical_margin": batch_ref_critical_margin_sum / batch_denom,

                    "full_margin_improvement":(batch_policy_full_margin_sum - batch_ref_full_margin_sum) / batch_denom,

                    "critical_margin_improvement":(batch_policy_critical_margin_sum - batch_ref_critical_margin_sum) / batch_denom,

                    "policy_full_pearson":safe_pearson(batch_target_gaps, batch_policy_full_margins),

                    "ref_full_pearson":safe_pearson(batch_target_gaps, batch_ref_full_margins),

                    "policy_critical_pearson":safe_pearson(batch_target_gaps, batch_policy_critical_margins),

                    "ref_critical_pearson":safe_pearson(batch_target_gaps, batch_ref_critical_margins),

                    # WEIGHTED
                    "active_pairs": batch_active_pairs,
                    "weight_sum": batch_weight_sum,
                    "mean_weight": batch_weight_sum / batch_denom,
                }

                train_critic_site_count += batch_critical_correct
                train_critic_site_weights += batch_pair_count

                # 2. Original dataset CE loss
                ce_total_loss = 0.0
                ce_count = 0

                ce_rows = ce_df.sample(
                    n=min(args.ce_batch_size, len(ce_df)),
                    replace=False,
                )

                for _, ce_row in ce_rows.iterrows():
                    ce_pdb_id = ce_row["Sequence_ID"]
                    ce_seq = ce_row["GT_sequence"]

                    ce_batch = make_batch_from_pdb(
                        ce_pdb_id,
                        seq_override=ce_seq,
                        data_path=args.ce_pos_seq_coord_path,
                    )

                    X_ce, S_ce, mask_ce, lengths_ce, chain_M_ce, residue_idx_ce, mask_self_ce, chain_encoding_ce = featurize(ce_batch,device,)

                    mask_ce_loss = chain_M_ce * mask_ce

                    X_ce_noisy = add_backbone_noise_to_X(X_ce, args.flip2_backbone_noise)
                    _, logp_ce_all,_ = model_log_prob_per_res(model, X_ce_noisy, S_ce,mask_ce, chain_M_ce, residue_idx_ce, chain_encoding_ce,)
                    
                    ce_item_loss = ce_nll_loss(S_ce, logp_ce_all, mask_ce_loss)

                    ce_total_loss = ce_total_loss + ce_item_loss
                    ce_count += 1

                ce_loss = ce_total_loss / max(ce_count, 1)

                # 3. Final combined loss
                # loss = sppo_loss + args.lambda_ce * ce_loss
                loss = sppo_loss + args.lambda_ce * ce_loss + args.lambda_cls * cls_loss
                epoch_sppo_loss_sum += float(sppo_loss.detach().item())
                epoch_ce_loss_sum += float(ce_loss.detach().item())
                epoch_cls_loss_sum +=float(cls_loss.detach().item())
                epoch_total_loss_sum += float(loss.detach().item())

                # 4. Backward
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                m = model.module if hasattr(model, "module") else model

                film_gate_before = None
                film_gate_grad = None
                film_gate_sigmoid_before = None

                if hasattr(m, "film_gate"):
                    film_gate_before = m.film_gate.detach().cpu().item()
                    film_gate_sigmoid_before = torch.sigmoid(m.film_gate.detach()).cpu().item()

                    if m.film_gate.grad is not None:
                        film_gate_grad = m.film_gate.grad.detach().cpu().item()

            
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                total_step += 1
                if hasattr(m, "film_gate"):
                    film_gate_after = m.film_gate.detach().cpu().item()
                    film_gate_sigmoid_after = torch.sigmoid(m.film_gate.detach()).cpu().item()

                film_gate_raw, film_gate_sigmoid = get_film_gate_values(model)

                if (step + 1) % args.log_every == 0:
                    batch_policy_critical_acc = batch_critical_correct / max(batch_pair_count, 1)

                    logger.info(
                        f"Train minibatch | "
                        f"epoch={e+1} | "
                        f"step={step+1}/{steps_per_epoch} | "
                        f"global_step={total_step} | "
                        f"pairs={batch_pair_count} | "
                        f"ce_samples={ce_count} | "
                        f"total_loss={loss.item():.6f} | "
                        f"sppo_loss={sppo_loss.item():.6f} | "
                        f"ce_loss={ce_loss.item():.6f} | "
                        f"policy_full_acc={batch_metrics['policy_full_accuracy']:.6f} | "
                        f"ref_full_acc={batch_metrics['ref_full_accuracy']:.6f} | "
                        f"policy_critical_acc={batch_metrics['policy_critical_accuracy']:.6f} | "
                        f"ref_critical_acc={batch_metrics['ref_critical_accuracy']:.6f} | "
                        f"policy_full_margin={batch_metrics['policy_full_margin']:.6f} | "
                        f"ref_full_margin={batch_metrics['ref_full_margin']:.6f} | "
                        f"full_margin_improve={batch_metrics['full_margin_improvement']:.6f} | "
                        f"policy_critical_margin={batch_metrics['policy_critical_margin']:.6f} | "
                        f"ref_critical_margin={batch_metrics['ref_critical_margin']:.6f} | "
                        f"critical_margin_improve={batch_metrics['critical_margin_improvement']:.6f} | "
                        f"policy_full_pearson={batch_metrics['policy_full_pearson']:.6f} | "
                        f"ref_full_pearson={batch_metrics['ref_full_pearson']:.6f} | "
                        f"policy_critical_pearson={batch_metrics['policy_critical_pearson']:.6f} | "
                        f"ref_critical_pearson={batch_metrics['ref_critical_pearson']:.6f}| "
                        f"active_pairs={batch_metrics['active_pairs']}/{batch_pair_count} | "
                        f"mean_weight={batch_metrics['mean_weight']:.4f} | "
                    )                    
                    for src, sm in source_metrics.items():
                        n = max(sm["count"], 1)

                        logger.info(
                            f"Train minibatch source={src} | "
                            f"epoch={e+1} | "
                            f"step={step+1}/{steps_per_epoch} | "
                            f"global_step={total_step} | "
                            f"pairs={sm['count']} | "
                            f"policy_full_acc={sm['policy_full_correct'] / n:.6f} | "
                            f"ref_full_acc={sm['ref_full_correct'] / n:.6f} | "
                            f"policy_critical_acc={sm['policy_critical_correct'] / n:.6f} | "
                            f"ref_critical_acc={sm['ref_critical_correct'] / n:.6f} | "
                            f"policy_full_margin={sm['policy_full_margin_sum'] / n:.6f} | "
                            f"ref_full_margin={sm['ref_full_margin_sum'] / n:.6f} | "
                            f"full_margin_improve={(sm['policy_full_margin_sum'] - sm['ref_full_margin_sum']) / n:.6f} | "
                            f"policy_critical_margin={sm['policy_critical_margin_sum'] / n:.6f} | "
                            f"ref_critical_margin={sm['ref_critical_margin_sum'] / n:.6f} | "
                            f"critical_margin_improve={(sm['policy_critical_margin_sum'] - sm['ref_critical_margin_sum']) / n:.6f}"
                            f"active={sm['active']}/{sm['count']} | "
                            f"mean_weight={sm['weight_sum'] / n:.4f} | "
                        
                        )
               
                epoch_loss += loss.item()

                train_sum += loss.item()
                train_weights += torch.sum(mask).cpu().data.numpy()

            avg_train_loss = epoch_loss / steps_per_epoch
            elapsed = time.time() - t0
            avg_train_loss = epoch_loss / steps_per_epoch
            elapsed = time.time() - t0
            denom_pairs = max(epoch_pair_count, 1)
            denom_steps = max(steps_per_epoch, 1)

            train_metrics = {
                "train_total_loss": epoch_total_loss_sum / denom_steps,
                "train_sppo_loss": epoch_sppo_loss_sum / denom_steps,
                "train_cls_loss":epoch_cls_loss_sum / denom_steps,
                "train_ce_loss": epoch_ce_loss_sum / denom_steps,
                "train_policy_full_accuracy": epoch_policy_full_correct / denom_pairs,
                "train_ref_full_accuracy": epoch_ref_full_correct / denom_pairs,
                "train_policy_critical_accuracy": epoch_policy_critical_correct / denom_pairs,
                "train_ref_critical_accuracy": epoch_ref_critical_correct / denom_pairs,
                "train_policy_full_margin": epoch_policy_full_margin_sum / denom_pairs,
                "train_ref_full_margin": epoch_ref_full_margin_sum / denom_pairs,
                "train_policy_critical_margin": epoch_policy_critical_margin_sum / denom_pairs,
                "train_ref_critical_margin": epoch_ref_critical_margin_sum / denom_pairs,
                "train_full_margin_improvement":(epoch_policy_full_margin_sum - epoch_ref_full_margin_sum) / denom_pairs,
                "train_critical_margin_improvement":(epoch_policy_critical_margin_sum - epoch_ref_critical_margin_sum) / denom_pairs,
                "train_policy_full_pearson":safe_pearson(epoch_target_gaps, epoch_policy_full_margins),
                "train_ref_full_pearson":safe_pearson(epoch_target_gaps, epoch_ref_full_margins),
                "train_policy_critical_pearson":safe_pearson(epoch_target_gaps, epoch_policy_critical_margins),            
                "train_ref_critical_pearson":safe_pearson(epoch_target_gaps, epoch_ref_critical_margins),
                "train_active_pair_fraction": epoch_active_pairs / denom_pairs,
                "train_mean_weight": epoch_weight_sum / denom_pairs,
            

            }
            logger.info(
                f"Train epoch {e+1} | "
                f"total_loss={train_metrics['train_total_loss']:.6f} | "
                f"sppo_loss={train_metrics['train_sppo_loss']:.6f} | "
                f"cls_loss={train_metrics['train_cls_loss']:.6f}  | "
                f"ce_loss={train_metrics['train_ce_loss']:.6f} | "
                f"policy_full_acc={train_metrics['train_policy_full_accuracy']:.6f} | "
                f"ref_full_acc={train_metrics['train_ref_full_accuracy']:.6f} | "
                f"policy_critical_acc={train_metrics['train_policy_critical_accuracy']:.6f} | "
                f"ref_critical_acc={train_metrics['train_ref_critical_accuracy']:.6f} | "
                f"policy_full_margin={train_metrics['train_policy_full_margin']:.6f} | "
                f"ref_full_margin={train_metrics['train_ref_full_margin']:.6f} | "
                f"full_margin_improve={train_metrics['train_full_margin_improvement']:.6f} | "
                f"policy_critical_margin={train_metrics['train_policy_critical_margin']:.6f} | "
                f"ref_critical_margin={train_metrics['train_ref_critical_margin']:.6f} | "
                f"critical_margin_improve={train_metrics['train_critical_margin_improvement']:.6f} | "
                f"policy_full_pearson={train_metrics['train_policy_full_pearson']:.6f} | "
                f"ref_full_pearson={train_metrics['train_ref_full_pearson']:.6f} | "
                f"policy_critical_pearson={train_metrics['train_policy_critical_pearson']:.6f} | "
                f"ref_critical_pearson={train_metrics['train_ref_critical_pearson']:.6f} |"
                f"active_frac={train_metrics['train_active_pair_fraction']:.4f} | "
                f"mean_weight={train_metrics['train_mean_weight']:.4f} | "
            )      
            film_gate_raw, film_gate_sigmoid = get_film_gate_values(model)


            if film_gate_raw is not None:
                logger.info(
                    f"FiLM gate | "
                    f"epoch={e+1} | "
                    f"step={step+1}/{steps_per_epoch} | "
                    f"global_step={total_step} | "
                    f"raw={film_gate_raw:.10f} | "
                    f"sigmoid={film_gate_sigmoid:.10f}"
                )
            if hasattr(m, "esm_film"):

                logger.info(
                    f"========== FiLM module statistics | epoch={e+1} =========="
                )

                for name, p in m.esm_film.named_parameters():

                    if not p.requires_grad:
                        continue

                    weight_norm = p.detach().norm().item()

                    grad_norm = (
                        p.grad.detach().norm().item()
                        if p.grad is not None
                        else None
                    )

                    # Parameter change since previous epoch
                    weight_change = (
                        p.detach().cpu() - prev_film_params[name]
                    ).norm().item()

                    logger.info(
                        f"FiLM layer | "
                        f"name={name} | "
                        f"shape={tuple(p.shape)} | "
                        f"weight_norm={weight_norm:.6f} | "
                        f"grad_norm={grad_norm} | "
                        f"weight_change={weight_change:.6e}"
                    )

                    # Update stored weights
                    prev_film_params[name] = p.detach().cpu().clone()
                    
            val_metrics = evaluate_flip2_preference_loader(
                model,
                ref_model,
                flip2_val_rows,
                device,
                args,
                logger=logger,
                esm_index=esm_index,
                esm_wt=esm_wt,
                relevance=relevance,
                backbone=backbone,
            )

            logger.info(
                f"Validation epoch {e+1} | "
                f"pairs={val_metrics['val_pairs']} | "
                f"skipped_zero_pair_batches={val_metrics['val_skipped_zero_pair_batches']} | "
                f"val_sppo_loss={val_metrics['val_sppo_loss']:.6f} | "
                f"val_policy_full_acc={val_metrics['val_policy_full_accuracy']:.6f} | "
                f"val_ref_full_acc={val_metrics['val_ref_full_accuracy']:.6f} | "
                f"val_policy_critical_acc={val_metrics['val_policy_critical_accuracy']:.6f} | "
                f"val_ref_critical_acc={val_metrics['val_ref_critical_accuracy']:.6f} | "
                f"val_policy_full_margin={val_metrics['val_policy_full_margin']:.6f} | "
                f"val_ref_full_margin={val_metrics['val_ref_full_margin']:.6f} | "
                f"val_full_margin_improve={val_metrics['val_full_margin_improvement']:.6f} | "
                f"val_policy_critical_margin={val_metrics['val_policy_critical_margin']:.6f} | "
                f"val_ref_critical_margin={val_metrics['val_ref_critical_margin']:.6f} | "
                f"val_critical_margin_improve={val_metrics['val_critical_margin_improvement']:.6f} | "
                f"val_policy_full_pearson={val_metrics['val_policy_full_pearson']:.6f} | "
                f"val_ref_full_pearson={val_metrics['val_ref_full_pearson']:.6f} | "
                f"val_policy_critical_pearson={val_metrics['val_policy_critical_pearson']:.6f} | "
                f"val_ref_critical_pearson={val_metrics['val_ref_critical_pearson']:.6f}"
            )
            current_val_score = val_metrics["val_policy_critical_accuracy"]

            if current_val_score > best_val_score:
                best_val_score = current_val_score
                save_path = os.path.join(base_folder, "model_weights", "best.pt")
                torch.save({
                    "epoch": e + 1,
                    "step": total_step,
                    "num_edges": args.num_neighbors,
                    "noise_level": args.flip2_backbone_noise,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_score": best_val_score,
                    "val_metrics": val_metrics,
                    "train_metrics": train_metrics,
                }, save_path)

                logger.info(
                    f"Saved new best model to {save_path} "
                    f"(val_policy_critical_accuracy={best_val_score:.6f})"
                )
            model.train()

            
            
            
            checkpoint_filename_last = base_folder+'model_weights/epoch_last.pt'.format(e+1, total_step)
            torch.save({
                        'epoch': e+1,
                        'step': total_step,
                        'num_edges' : args.num_neighbors,
                        'noise_level': args.backbone_noise,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        }, checkpoint_filename_last)

            if (e+1) % args.save_model_every_n_epochs == 0:
                checkpoint_filename = base_folder+'model_weights/epoch{}_step{}.pt'.format(e+1, total_step)
                torch.save({
                        'epoch': e+1,
                        'step': total_step,
                        'num_edges' : args.num_neighbors,
                        'noise_level': args.backbone_noise, 
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        }, checkpoint_filename)


if __name__ == "__main__":  
    argparser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    #argparser.add_argument("--path_for_training_data", type=str, default="/data/datasets/nilufer/CAPEMPNN/CAPE_MPNN/data/input/CAPE-MPNN/pdb_2021aug02", help="path for loading training data") 
    argparser.add_argument("--path_for_outputs", type=str, default="./Flip2", help="path for logs and model weights")
    argparser.add_argument("--previous_checkpoint", type=str, default="", help="path for previous model weights, e.g. file.pt")
    argparser.add_argument("--num_epochs", type=int, default=20, help="number of epochs to train for")
    argparser.add_argument("--save_model_every_n_epochs", type=int, default=2, help="save model weights every n epochs")
    argparser.add_argument("--reload_data_every_n_epochs", type=int, default=2, help="reload training data every n epochs")
    argparser.add_argument("--num_examples_per_epoch", type=int, default=1000000, help="number of training example to load for one epoch")
    argparser.add_argument("--batch_size", type=int, default=10000, help="number of tokens for one batch")
    argparser.add_argument("--max_protein_length", type=int, default=10000, help="maximum length of the protein complext")
    argparser.add_argument("--hidden_dim", type=int, default=128, help="hidden model dimension")
    argparser.add_argument("--num_encoder_layers", type=int, default=3, help="number of encoder layers") 
    argparser.add_argument("--num_decoder_layers", type=int, default=3, help="number of decoder layers")
    argparser.add_argument("--num_neighbors", type=int, default=48, help="number of neighbors for the sparse graph")   
    argparser.add_argument("--dropout", type=float, default=0.1, help="dropout level; 0.0 means no dropout")
    argparser.add_argument("--backbone_noise", type=float, default=0.02, help="amount of noise added to backbone during training")   
    argparser.add_argument("--rescut", type=float, default=3.5, help="PDB resolution cutoff")
    argparser.add_argument("--debug", type=bool, default=False, help="minimal data loading for debugging")
    argparser.add_argument("--gradient_norm", type=float, default=-1.0, help="clip gradient norm, set to negative to omit clipping")
    argparser.add_argument("--mixed_precision", type=bool, default=True, help="train with mixed precision")
    argparser.add_argument("--csv_path_train", type=str, default="/dapustor/nilufer/ProteinMPNN/flip2_data/imine_reductase_two_to_many.csv", help="CSV with training positive/negative sequence pairs")
    argparser.add_argument("--train_pos_seq_coord_path", type=str, default="/dapustor/nilufer/ProteinMPNN/flip2_data/structure", help="path for loading training data") 
    argparser.add_argument("--val_pos_seq_coord_path", type=str, default="/dapustor/nilufer/YYH/ProteinMPNN/data/val_pos_seq_coords_with_mask", help="path for loading training data") 
    argparser.add_argument("--beta", type=float, default=0.2)
    argparser.add_argument("--lambda_ce", type=float, default=0.2)
    argparser.add_argument("--flip2_backbone_noise", type=float, default=0.0)
    argparser.add_argument("--ce_csv_path_train", type=str, default="/dapustor/nilufer/YYH/ProteinMPNN/data/train_protein_mpnn_final.csv", help="CSV with training positive/negative sequence pairs for contrastive learning")
    argparser.add_argument("--ce_pos_seq_coord_path", type=str, default="/dapustor/nilufer/YYH/ProteinMPNN/data/train_pos_seq_coords_with_mask", help="path for loading contrastive learning training data")     
    argparser.add_argument("--flip2_minibatch_size", type=int, default=10)
    argparser.add_argument("--max_pairs_per_step", type=int, default=10)
    argparser.add_argument("--ce_batch_size", type=int, default=1)
    argparser.add_argument("--pair_threshold", type=float, default=1)
    argparser.add_argument("--flip2_pdb_id", type=str, default="5OCM_B")
    argparser.add_argument("--log_every", type=int, default=1)
    argparser.add_argument("--real_pairs_per_step", type=int, default=2)
    argparser.add_argument("--onthefly_pairs_per_step", type=int, default=8)
    argparser.add_argument("--positive_pool_csv",type=str,default="/dapustor/nilufer/ProteinMPNN/flip2_data/imine_reductase_three_to_many.csv", )
    argparser.add_argument("--real_negative_csv",type=str,default="/dapustor/nilufer/ProteinMPNN/flip2_data/inactive_seq_three_mutations.csv",)
    argparser.add_argument("--positive_threshold",type=float,default=0.5)
    argparser.add_argument("--num_real_pairs",type=int,default=3,)
    argparser.add_argument("--esm_index_csv", type=str, default=None)
    argparser.add_argument("--esm_dim", type=int, default=1280)
    argparser.add_argument("--use_esm_film", action="store_true")
    argparser.add_argument( "--esm_film_type",type=str,default="mlp",choices=["mlp", "attn_pool"],)
    argparser.add_argument("--gate_lr", type=float, default=1e-4, help="learning rate for FiLM gate parameter")
    argparser.add_argument("--esm_wt_relative", action="store_true",help="Feed FiLM the WT-subtracted embedding (e_seq - e_WT)")
    argparser.add_argument("--wt_esm_path", type=str,default="/dapustor/nilufer/ProteinMPNN/esm_emb/layer33/WT_embedding/56e8669d65085430937875b4aaf60b53.pt",help="Path to the WT ESM embedding .pt file")
    argparser.add_argument("--use_activity_weighting", action="store_true",help="Weight each preference pair by activity relevance")
    argparser.add_argument("--relevance_tau", type=float, default=0.5,help="Activity percentile below which pairs get zero weight")
    argparser.add_argument("--relevance_alpha", type=float, default=2.0,help="Boost for pairs whose positive is highly active")
    argparser.add_argument("--loss_name", type=str, default="mask_sppo",choices=["mask_sppo", "sppo"],help="mask_sppo: loss on differing residues only. ""sppo: loss over the full sequence.")
    argparser.add_argument("--lambda_cls", type=float, default=0.1)
    argparser.add_argument("--num_classes", type=int, default=4)
    args = argparser.parse_args()
    main(args)