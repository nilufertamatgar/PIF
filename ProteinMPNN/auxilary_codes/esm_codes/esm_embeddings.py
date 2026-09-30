#!/usr/bin/env python3

import argparse
import hashlib
from pathlib import Path

import esm
import pandas as pd
import torch
from tqdm import tqdm

'''python precompute_esm_embeddings.py \
  --csv_files /dapustor/nilufer/ProteinMPNN/Amylase/csvs/base_two_to_many.csv \
  /dapustor/nilufer/ProteinMPNN/Amylase/csvs/two_to_many_act_seq_most_common_inactive_mut.csv \
  /dapustor/nilufer/ProteinMPNN/Amylase/csvs/two_to_many_wt_seq_most_common_inactive_mut.csv \
  --out_dir /dapustor/nilufer/ProteinMPNN/esm_emb/layer33/Amylase/2_to_Many_embeddings \
  --index_csv /dapustor/nilufer/ProteinMPNN/esm_emb/layer33/Amylase/2_to_Many_embedding_index.csv \
  --repr_layer 33 \
  --device cuda'''


def seq_to_id(sequence):
    return hashlib.md5(sequence.encode()).hexdigest()


def load_sequences(csv_files, sequence_col):
    sequences = []

    for csv_file in csv_files:
        df = pd.read_csv(csv_file)

        if sequence_col not in df.columns:
            raise KeyError(
                f"Column '{sequence_col}' not found in {csv_file}. "
                f"Available columns: {list(df.columns)}"
            )

        sequences.extend(
            df[sequence_col]
            .dropna()
            .astype(str)
            .str.strip()
            .tolist()
        )

    return sorted(set(sequences))


def load_esm_model(model_path, device):
    if model_path:
        print(f"[INFO] Loading local ESM checkpoint: {model_path}")
        model, alphabet = esm.pretrained.load_model_and_alphabet_local(model_path)
    else:
        print("[INFO] Loading ESM-2 t33 650M from esm.pretrained")
        model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()

    model.eval()
    model = model.to(device)

    return model, alphabet


def main(args):
    out_dir = Path(args.out_dir)
    index_csv = Path(args.index_csv)

    out_dir.mkdir(parents=True, exist_ok=True)
    index_csv.parent.mkdir(parents=True, exist_ok=True)

    print("[INFO] Loading sequences...")
    sequences = load_sequences(args.csv_files, args.sequence_col)
    print(f"[INFO] Unique sequences: {len(sequences)}")

    model, alphabet = load_esm_model(args.model_path, args.device)
    batch_converter = alphabet.get_batch_converter()

    esm_dim = model.embed_dim
    print(f"[INFO] ESM embedding dim: {esm_dim}")
    print(f"[INFO] Using representation layer: {args.repr_layer}")

    rows = []

    for seq in tqdm(sequences, desc="Computing ESM layer-33 embeddings"):
        seq = seq.strip()
        seq_id = seq_to_id(seq)
        out_path = out_dir / f"{seq_id}.pt"

        if out_path.exists() and not args.overwrite:
            rows.append({
                "sequence_id": seq_id,
                "sequence": seq,
                "esm_path": str(out_path),
                "length": len(seq),
                "esm_dim": esm_dim,
                "repr_layer": args.repr_layer,
            })
            continue

        data = [(seq_id, seq)]
        _, _, tokens = batch_converter(data)
        tokens = tokens.to(args.device)

        with torch.no_grad():
            results = model(
                tokens,
                repr_layers=[args.repr_layer],
                return_contacts=False,
            )

        token_repr = results["representations"][args.repr_layer]

        # Remove BOS/EOS. Keep only residue positions.
        emb = token_repr[0, 1:len(seq) + 1, :].detach().cpu().float()

        if emb.shape != (len(seq), esm_dim):
            raise ValueError(
                f"Embedding shape mismatch for {seq_id}: "
                f"expected {(len(seq), esm_dim)}, got {tuple(emb.shape)}"
            )

        torch.save(emb, out_path)

        rows.append({
            "sequence_id": seq_id,
            "sequence": seq,
            "esm_path": str(out_path),
            "length": len(seq),
            "esm_dim": esm_dim,
            "repr_layer": args.repr_layer,
        })

    index_df = pd.DataFrame(rows)
    index_df.to_csv(index_csv, index=False)

    print(f"[DONE] Saved embeddings to: {out_dir}")
    print(f"[DONE] Saved index CSV to: {index_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--csv_files", nargs="+", required=True)
    parser.add_argument("--sequence_col", default="sequence")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--index_csv", required=True)
    parser.add_argument("--repr_layer", type=int, default=33)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()
    main(args)