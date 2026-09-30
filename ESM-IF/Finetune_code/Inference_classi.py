#!/usr/bin/env python3
import argparse
import os
import sys
import traceback
from pathlib import Path
from tqdm import tqdm

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import esm
from esm.inverse_folding.util import CoordBatchConverter
from esm.inverse_folding.multichain_util import _concatenate_coords
# from esm.inverse_folding.gvp_transformer import ESMIFFiLM
from biotite.sequence.io.fasta import FastaFile, get_sequences
from torch.utils.data import DataLoader
from esm.inverse_folding.util import (
    load_structure,
    extract_coords_from_structure,
    load_coords,
    get_sequence_loss,
    get_encoder_output,
)

from model_utils import forward_logits,ESMIFFiLM
from flip2_utils import load_esm_index

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from utils import set_seed, make_logger, ensure_output_paths


# ============================================================
# NON-FiLM SCORING (unchanged behaviour)
# ============================================================
def safe_score_sequence(model, alphabet, coords, seq):
    loss, target_padding_mask = get_sequence_loss(model, alphabet, coords, seq)
    ll_fullseq = -np.sum(loss * ~target_padding_mask) / np.sum(~target_padding_mask)

    coord_mask = np.all(np.isfinite(coords), axis=(-1, -2))
    min_len = min(len(loss), len(coord_mask))
    ll_withcoord = -np.sum(loss[:min_len] * coord_mask[:min_len]) / np.sum(coord_mask[:min_len])

    return ll_fullseq, ll_withcoord


def score_sequence_in_complex(model, alphabet, coords, target_chain_id, target_seq,
                              padding_length=10):
    all_coords = _concatenate_coords(coords, target_chain_id)

    loss, target_padding_mask = get_sequence_loss(model, alphabet, all_coords, target_seq)
    ll_fullseq = -np.sum(loss * ~target_padding_mask) / np.sum(~target_padding_mask)

    coord_mask = np.all(np.isfinite(coords[target_chain_id]), axis=(-1, -2))
    min_len = min(len(loss), len(coord_mask))
    ll_withcoord = -np.sum(loss[:min_len] * coord_mask[:min_len]) / np.sum(coord_mask[:min_len])

    return ll_fullseq, ll_withcoord


# ============================================================
# ESM EMBEDDING LOOKUP
# ============================================================
def esm_index_key_kind(esm_index):
    """Guess whether the index is keyed by sequence string or by an id."""
    k = next(iter(esm_index))
    is_seq = len(k) > 30 and set(k.upper()) <= set("ACDEFGHIKLMNPQRSTVWYXBZJUO")
    return "sequence" if is_seq else "id"


def load_esm_embedding(key, esm_index, device):
    if key not in esm_index:
        raise KeyError(f"Not in ESM index: {str(key)[:422]}...")

    esm_emb = torch.load(esm_index[key], map_location=device, weights_only=False)

    if isinstance(esm_emb, dict):
        for k in ("embedding", "esm_emb", "representations"):
            if k in esm_emb:
                esm_emb = esm_emb[k]
                break
        else:
            tensors = [v for v in esm_emb.values() if torch.is_tensor(v)]
            if not tensors:
                raise KeyError(f"No tensor found in {esm_index[key]}; "
                               f"keys={list(esm_emb.keys())}")
            esm_emb = tensors[0]

    esm_emb = esm_emb.float()
    if esm_emb.dim() == 2:              # [L, D] -> [1, L, D]
        esm_emb = esm_emb.unsqueeze(0)

    return esm_emb.to(device)


# ============================================================
# FiLM SCORING
# ============================================================
def score_sequence_film(model, coords, seq, esm_emb, alphabet, batch_converter, device):
    """Average per-residue log-likelihood under ESM-IF + FiLM.

    coords : [L, 3, 3]
    seq    : string of length L
    esm_emb: [L, D] or [1, L, D]
    """
    if esm_emb.dim() == 2:
        esm_emb = esm_emb.unsqueeze(0)
    esm_emb = esm_emb.to(device)

    if esm_emb.size(1) != len(seq):
        raise ValueError(
            f"ESM embedding length {esm_emb.size(1)} != sequence length {len(seq)}"
        )

    logits, target, target_padding_mask, class_logits = forward_logits(
        model=model,
        coords=[coords],
        seqs=[seq],
        alphabet=alphabet,
        batch_converter=batch_converter,
        device=device,
        esm_emb=esm_emb,
    )

    # logits: [B, V, L] ; target: [B, L]
    log_probs = F.log_softmax(logits, dim=1)
    token_log_probs = torch.gather(log_probs, dim=1, index=target.unsqueeze(1)).squeeze(1)

    valid = (~target_padding_mask).to(token_log_probs.dtype)
    ll = (token_log_probs * valid).sum(dim=1) / valid.sum(dim=1)

    class_probs = torch.softmax(class_logits,dim=-1)
    

    return ll.item(), class_probs.cpu().detach().numpy()


# ============================================================
# BACKBONE SCORING (FASTA)
# ============================================================
def _resolve_device(args):
    if torch.cuda.is_available() and not getattr(args, "nogpu", False):
        return args.device if args.device and args.device != "cpu" else "cuda:0"
    return "cpu"


def _score_fasta(model, alphabet, args, coords, score_fn, device,
                 esm_index=None, batch_converter=None, key_kind=None):
    """Iterate a FASTA and write seqid, log_likelihood, predicted_class, probs."""
    infile = FastaFile()
    infile.read(args.seqfile)
    seqs = get_sequences(infile)

    Path(args.outpath).parent.mkdir(parents=True, exist_ok=True)

    n_ok = n_skip = 0
    with open(args.outpath, "w") as fout:
        # updated header with classification columns
        if args.use_esm_film:
            fout.write("seqid,log_likelihood,predicted_class,prob_class_0,prob_class_1,prob_class_2,prob_class_3\n")
        else:
            fout.write("seqid,log_likelihood\n")

        for header, seq in tqdm(seqs.items()):
            seq = str(seq)
            try:
                if args.use_esm_film:
                    key = seq if key_kind == "sequence" else str(header)
                    esm_emb = load_esm_embedding(key, esm_index, device)
                    ll, class_probs = score_sequence_film(model, coords, seq, esm_emb, alphabet, batch_converter, device,)
                    # class_probs shape: [1, num_classes]
                    probs = class_probs[0]  # [num_classes]
                    predicted_class = int(np.argmax(probs))

                    fout.write(
                        f"{header},{ll},"
                        f"{predicted_class},"
                        f"{probs[0]:.4f},{probs[1]:.4f},{probs[2]:.4f},{probs[3]:.4f}\n"
                    )
                else:
                    ll, _ = score_fn(seq)
                    ll = float(ll)
                    fout.write(f"{header},{ll}\n")

                n_ok += 1

            except Exception as e:
                n_skip += 1
                if n_skip <= 3:
                    print(f"[Skip] {header}: {e}")
                    print(traceback.format_exc())

    print(f"\nScored {n_ok}, skipped {n_skip}")
    print(f"Results saved to {args.outpath}")


def score_singlechain_backbone(model, alphabet, args, esm_index=None):
    device = _resolve_device(args)
    model = model.to(device).eval()
    print(f"Model on {device}")

    if args.outpath is None:
        args.outpath = f"{args.out_dir}/{Path(args.pdbfile).stem}_{args.chain}_scores.csv"

    coords, native_seq = load_coords(args.pdbfile, args.chain)
    print("Native sequence loaded from structure file:")
    print(native_seq, "\n")

    batch_converter = CoordBatchConverter(alphabet)
    key_kind = esm_index_key_kind(esm_index) if esm_index else None
    
    with torch.no_grad():
        try:
            if args.use_esm_film:
                esm_emb = load_esm_embedding(
                    native_seq if key_kind == "sequence" else "native", esm_index, device
                )
                ll, class_probs = score_sequence_film(model, coords, native_seq, esm_emb,alphabet, batch_converter, device)
            else:
                ll, _ = safe_score_sequence(model, alphabet, coords, native_seq)
                ll = float(ll)

            print("Native sequence")
            print(f"Log likelihood: {ll:.4f}")
            print(f"Perplexity: {np.exp(-ll):.4f}\n")

        except KeyError:
            print("[Info] Native (PDB) sequence has no ESM embedding — "
                  "skipping its diagnostic score.\n")

        if getattr(args, "seqfile", None):
            print("Scoring variant sequences from sequence file..\n")
            _score_fasta(
                model, alphabet, args, coords,
                score_fn=lambda s: safe_score_sequence(model, alphabet, coords, s),
                device=device, esm_index=esm_index,
                batch_converter=batch_converter, key_kind=key_kind,
            )


def score_multichain_backbone(model, alphabet, args, esm_index=None):
    device = _resolve_device(args)
    model = model.to(device).eval()
    print(f"Model on {device}")

    if args.outpath is None:
        args.outpath = f"{args.out_dir}/{Path(args.pdbfile).stem}_{args.chain}_scores.csv"
    Path(args.outpath).parent.mkdir(parents=True, exist_ok=True)

    structure = load_structure(args.pdbfile)
    coords, native_seqs = esm.inverse_folding.multichain_util.extract_coords_from_complex(
        structure
    )
    target_chain_id = args.chain
    native_seq = native_seqs[target_chain_id]

    print("Native sequence loaded from structure file:")
    print(native_seq, "\n")
    print(f"Chains in structure: {list(coords.keys())}")

    batch_converter = CoordBatchConverter(alphabet)
    key_kind = esm_index_key_kind(esm_index) if esm_index else None

    # FiLM alignment assumes T = L + 2, which only holds when the coordinate
    # set has the same length as the scored sequence. With extra chains the
    # concatenated coords are longer and the mapping breaks.
    film_coords = coords[target_chain_id]
    if args.use_esm_film and len(coords) > 1:
        raise NotImplementedError(
            f"--use_esm_film with {len(coords)} chains is not supported: the "
            f"concatenated coordinates no longer align 1:1 with the ESM "
            f"embedding. Use --mode singlechain, or extract the target chain."
        )

    with torch.no_grad():
        try:
            if args.use_esm_film:
                esm_emb = load_esm_embedding(
                    native_seq if key_kind == "sequence" else "native", esm_index, device
                )
                ll,class_probs = score_sequence_film(model, film_coords, native_seq, esm_emb,
                                         alphabet, batch_converter, device)
            else:
                ll, _ = score_sequence_in_complex(model, alphabet, coords,
                                                  target_chain_id, native_seq)
                ll = float(ll)

            print("Native sequence")
            print(f"Log likelihood: {ll:.4f}")
            print(f"Perplexity: {np.exp(-ll):.4f}\n")

        except KeyError:
            print("[Info] Native (PDB) sequence has no ESM embedding — "
                  "skipping its diagnostic score.\n")

        if getattr(args, "seqfile", None):
            print("Scoring variant sequences from sequence file..\n")
            _score_fasta(
                model, alphabet, args, film_coords,
                score_fn=lambda s: score_sequence_in_complex(
                    model, alphabet, coords, target_chain_id, s
                ),
                device=device, esm_index=esm_index,
                batch_converter=batch_converter, key_kind=key_kind,
            )


# ============================================================
# CHECKPOINT LOADING
# ============================================================
def load_ckpt_inference(ckpt_path, model_name, device="cpu", log=None,
                        use_esm_film=False, esm_dim=1280, esm_film_type="mlp",num_classes=4):
    base_model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()

    if use_esm_film:
        model = ESMIFFiLM(
            base_model=base_model,
            esm_dim=esm_dim,
            use_esm_film=True,
            esm_film_type=esm_film_type,
            dropout=0.1,
            num_classes=4
        )
    else:
        model = base_model

    model.to(device).eval()

    if ckpt_path:
        state = torch.load(ckpt_path, map_location=device, weights_only=False)

        for key in ("model_state_dict", "model_state", "state_dict"):
            if isinstance(state, dict) and key in state:
                sd = state[key]
                break
        else:
            sd = state

        missing, unexpected = model.load_state_dict(sd, strict=False)

        def _log(msg):
            (log or print)(msg)

        _log(f"[INFO] Loaded {ckpt_path} -> {model_name}")
        _log(f"[INFO] missing={len(missing)} unexpected={len(unexpected)}")

        # strict=False would otherwise let a wrapper/checkpoint mismatch pass
        # silently and score with pretrained weights.
        if unexpected:
            raise RuntimeError(
                f"{len(unexpected)} unexpected keys — wrapper/checkpoint mismatch. "
                f"First few: {unexpected[:5]}"
            )

        if use_esm_film:
            film_missing = [k for k in missing if "esm_film" in k or "film_gate" in k]
            if film_missing:
                raise RuntimeError(
                    f"FiLM weights absent from checkpoint: {film_missing[:5]}"
                )
            _log(f"[FiLM] gate_raw={model.film_gate.item():.6f} | "
                f"gate_sigmoid={torch.sigmoid(model.film_gate).item():.6f}")

            
            cls_missing = [k for k in missing if "classifier" in k]
            if cls_missing:
                raise RuntimeError(
                    f"Classifier weights absent from checkpoint: {cls_missing[:5]}"
                )
            _log(f"[Classifier] weights loaded successfully")

    return model, alphabet


# ============================================================
# BATCH MODE (one PDB per row)
# ============================================================
def main_inference(args):
    set_seed(args.seed)
    log, log_f = make_logger(args.log_file)
    
    device = args.device if torch.cuda.is_available() else 'cpu'
    model, alphabet = load_ckpt_inference(args.model_path, args.model_name, device=device, log=log)
    model.eval()

    test_ds = pd.read_csv(args.test_csv_path)
    out_csv_dir = ensure_output_paths(f"{args.out_dir}/perplexity/")

    results = []

    for row in tqdm(test_ds.itertuples(index=False), total=len(test_ds), desc="Inference"):
        seq_id = str(row.Sequence_ID)
        pdb_name, chain_id = seq_id.split('_')
        fpath = f"{args.pdb_folder_path}/{pdb_name}.pdb"

        try:
            structure = esm.inverse_folding.util.load_structure(fpath, chain_id)
            coords, native_seq = esm.inverse_folding.util.extract_coords_from_structure(structure)
            ll_fullseq, _ = esm.inverse_folding.util.score_sequence(model, alphabet, coords, native_seq)
        except Exception as e:
            log(f"[Skip] {seq_id} is skipped due to {e}")
            continue

        results.append({
            "Sequence_ID": seq_id,
            "GT_sequence": native_seq,
            "loglikelihood": ll_fullseq.item(),
            "perplexity": float(np.exp(-ll_fullseq.item()))
        })

    seq_csv_path = f"{out_csv_dir}/{args.model_name}.csv"
    df_out = pd.DataFrame(results)
    df_out.to_csv(seq_csv_path, index=False)
    log(f"File saved: {seq_csv_path}")
    log_f.close()


# ============================================================
# CLI
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ESM-IF Inference / Backbone Scoring")

    # ---------------- Data ----------------
    parser.add_argument("--pdb_folder_path", type=str, help="Folder containing PDB samples")
    parser.add_argument("--test_csv_path", type=str, help="CSV file mapping ids to sequences")
    parser.add_argument("--pdbfile", type=str, help="Single PDB file path for scoring functions")
    parser.add_argument("--seqfile", type=str, help="FASTA file of variant sequences (optional)")
    parser.add_argument("--outpath", type=str, help="Output CSV file path for scoring results")
    parser.add_argument("--chain", type=str, help="Chain ID to score (single or multichain)")

    # ---------------- System ----------------
    parser.add_argument("--seed", type=int, default=42, help="Random Seed")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda:N)")
    parser.add_argument("--nogpu", action="store_true", help="Do not use GPU even if available")

    # ---------------- I/O ----------------
    parser.add_argument("--model_path", type=str, default="", help="Path to checkpoint")
    parser.add_argument("--model_name", type=str, default=None, help="Name of the model checkpoint")
    parser.add_argument("--out_dir", type=str, default="./inference/outputs")
    parser.add_argument("--log_file", type=str, default="./inference/logs")

    # ---------------- Mode ----------------
    parser.add_argument("--mode", type=str,
                        choices=["batch", "singlechain", "multichain"], default="batch")

    # ---------------- FiLM ----------------
    parser.add_argument("--use_esm_film", action="store_true",
                        help="Use ESM-conditioned FiLM during inference")
    parser.add_argument("--esm_index_csv", type=str, default=None,
                        help="CSV mapping sequences/IDs to precomputed ESM embeddings")
    parser.add_argument("--esm_dim", type=int, default=1280)
    parser.add_argument("--esm_film_type", type=str, default="mlp", choices=["mlp"])
    parser.add_argument("--num_classes", type=int, default=4)

    args = parser.parse_args()

    if args.mode == "batch":
        main_inference(args)
    else:
        if args.use_esm_film and args.esm_index_csv is None:
            raise ValueError("--use_esm_film requires --esm_index_csv")

        esm_index = load_esm_index(args.esm_index_csv) if args.use_esm_film else None
        if esm_index:
            k = next(iter(esm_index))
            print(f"[INFO] esm_index: {len(esm_index)} entries, "
                  f"kind={esm_index_key_kind(esm_index)}, example key={str(k)[:40]!r}")

        model, alphabet = load_ckpt_inference(
            args.model_path, args.model_name,
            device=_resolve_device(args),
            use_esm_film=args.use_esm_film,
            esm_dim=args.esm_dim,
            esm_film_type=args.esm_film_type,
            num_classes=args.num_classes
        )

        if args.mode == "singlechain":
            score_singlechain_backbone(model, alphabet, args, esm_index=esm_index)
        else:
            score_multichain_backbone(model, alphabet, args, esm_index=esm_index)