import argparse, os, sys
import glob
from pathlib import Path
from tqdm import tqdm

import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import esm
from esm.inverse_folding.util import CoordBatchConverter, score_sequence

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from utils import set_seed, make_logger, ensure_output_paths, find_all_chains, get_coords_and_sequence
from dataset import ESMIFPreferenceDataset, collate_fn
from model_utils import prepare_input, sample_with_logit


# ------------------
# Load Model Ckpt
# ------------------
def load_ckpt_inference(ckpt_path, model_name, device="cpu", log=None):
    model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
    model.to(device).eval()

    if ckpt_path:
        state = torch.load(ckpt_path, map_location=device)

        # support different checkpoint formats
        if "model_state" in state:
            weights = state["model_state"]
        elif "model_state_dict" in state:
            weights = state["model_state_dict"]
        else:
            # raw model.state_dict()
            weights = state

        # model.load_state_dict(weights)
                # Checkpoints from the ESMIFFiLM wrapper prefix every base-model key
        # with "base." and add FiLM keys. Strip the prefix and drop FiLM so
        # the finetuned weights load into a plain GVPTransformerModel.
        if any(k.startswith("base.") for k in weights):
            weights = {
                k[len("base."):]: v
                for k, v in weights.items()
                if k.startswith("base.")
            }
            if log:
                log(f"[INFO] stripped 'base.' prefix -> {len(weights)} keys")

        missing, unexpected = model.load_state_dict(weights, strict=False)

        if log:
            log(f"[INFO] missing={len(missing)} unexpected={len(unexpected)}")

        if missing or unexpected:
            raise RuntimeError(
                f"Load mismatch — missing={len(missing)}, unexpected={len(unexpected)}. "
                f"missing[:5]={missing[:5]}, unexpected[:5]={unexpected[:5]}"
            )

        if log:
            log(f"[INFO] Loaded model from {ckpt_path} → model_name={model_name}")

            if isinstance(state, dict):
                if "epoch" in state:
                    log(f"[INFO] checkpoint epoch={state['epoch']}")

                if "best_val_accuracy" in state:
                    log(f"[INFO] best val accuracy={state['best_val_accuracy']}")

    return model, alphabet


# ------------------
# Sample & Save
# ------------------
def sample_multiple_sequences(model, coords, n_samples, temperature, device, seed=42, save_path=None, positive_seq=None, partial_seq=None):
    # coords = np.array([L, 3, 3]), positive_seq = L
    set_seed(seed)

    sampled_seq_list = []
    sampled_tok_list = []
    log_prob_list = []
    recovery_list = []

    best_idx = -1
    best_recovery = -1.0

    for i in range(n_samples):
        with torch.no_grad():
            sampled_seq, sampled_tok, logits = sample_with_logit(model, coords, partial_seq=partial_seq, temperature=temperature, device=device)  # sampled_tok = tensor[L], logits = tensor[B, 35, L]

        # Log Probability
        log_prob = F.log_softmax(logits, dim=1)  # [B, V, L]

        sampled_seq_list.append(sampled_seq)
        sampled_tok_list.append(sampled_tok.detach().clone())
        log_prob_list.append(log_prob.detach().clone())

        # Sequence recovery against the native sequence
        if positive_seq is not None:
            recovery = float(np.mean([a == b for a, b in zip(positive_seq, sampled_seq)]))
            recovery_list.append(recovery)

            if recovery > best_recovery:
                best_recovery = recovery
                best_idx = i
        else:
            recovery_list.append(float("nan"))

    # With no reference sequence there is no "best" -- fall back to the first.
    if best_idx < 0:
        best_idx = 0

    if save_path:
        save_dict = {
            "sampled_seqs": sampled_seq_list,
            "sampled_tokens": torch.stack(sampled_tok_list, dim=0).cpu(),   # [n, L]
            "log_probs": torch.stack(log_prob_list, dim=0).cpu(),           # [n, B, 35, L]
            "recoveries": recovery_list,
            "best_index": best_idx,
        }
        torch.save(save_dict, save_path)

    return sampled_seq_list, sampled_tok_list, log_prob_list, best_idx, recovery_list


# ------------------
# Partial Seq (Fixed Positions)
# ------------------
def compute_partial_seq(folder_path, csv_name, native_seq):
    # preprocess fixed position using csv with masked position indices at column 0
    seq_aa = list(native_seq)

    csv_path = os.path.join(folder_path, f"{csv_name}.csv")

    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, header=None)
    indices = df.iloc[:, 0].tolist()

    for idx in indices:
        if 0 <= idx < len(seq_aa):
            seq_aa[idx] = '<mask>'

    return seq_aa


# ------------------
# Main
# ------------------
def main(args):
    log, log_f = make_logger(args.log_file)

    device = args.device if torch.cuda.is_available() else 'cpu'

    model, alphabet = load_ckpt_inference(args.model_path, args.model_name, device=device, log=log)
    model.eval()

    batch_converter = CoordBatchConverter(alphabet)

    model_id, epc = ((args.model_name).rsplit("_", 1) if args.model_name != "Baseline" else (args.model_name, "000"))

    seq_dir, log_prob_dir, log_prob_csv_dir = ensure_output_paths(
        f"{args.out_dir}/sampled_sequences/{model_id}",
        f"{args.out_dir}/log_probability/{model_id}/{epc}",
        f"{args.out_dir}/log_probability_csv/{model_id}/{epc}",
    )

    seq_results = []
    n_skipped = 0

    pdb_files = os.path.join(args.pdb_folder_path, "**", "*.pdb")

    for pdb_path in tqdm(glob.glob(pdb_files, recursive=True), desc="Inference"):
        pdb_name = Path(pdb_path).stem

        all_chains = find_all_chains(pdb_path)

        for chain_id in all_chains:
            seq_id = f"{pdb_name}_{chain_id}"
            save_path = f"{log_prob_dir}/{seq_id}.pt" if args.save_logprob else None

            try:
                coords, native_seq = get_coords_and_sequence(pdb_path, chain_id, log)

                # Native-sequence log-likelihood -> perplexity.
                # ll_fullseq is the MEAN per-residue log-likelihood, so
                # perplexity = exp(-ll). Unaffected by sampling temperature.
                with torch.no_grad():
                    ll_fullseq, _ = score_sequence(model, alphabet, coords, native_seq)

                ll_fullseq = float(ll_fullseq)

            except Exception as e:
                n_skipped += 1
                log(f"[Skip] {seq_id} is skipped due to {e}")
                continue

            partial_seq = None

            if args.partial_seq_path:
                partial_seq = compute_partial_seq(args.partial_seq_path, seq_id, native_seq)
                log(str(list(native_seq)))
                log(str(partial_seq))

            sampled_seq_list, sampled_tok_list, log_prob_list, idx, recovery_list = sample_multiple_sequences(
                model, coords, args.sample_n_seq, args.temperature, device, args.seed,
                save_path=save_path, positive_seq=native_seq, partial_seq=partial_seq,
            )

            sampled_seq_dict = {f"Sampled_sequence_{i}": v for i, v in enumerate(sampled_seq_list)}

            seq_results.append({
                "Sequence_ID": seq_id,
                "length": len(native_seq),
                "loglikelihood": ll_fullseq,
                "perplexity": float(np.exp(-ll_fullseq)),
                "best_recovery": recovery_list[idx],
                "mean_recovery": float(np.mean(recovery_list)),
                "std_recovery": float(np.std(recovery_list)),
                "n_samples": len(recovery_list),
                "GT_sequence": native_seq,
                "Best_Sample_Sequence": sampled_seq_list[idx],
                **{f"recovery_{i}": r for i, r in enumerate(recovery_list)},
                **sampled_seq_dict,
            })

            if args.save_logprob:
                best_log_prob = log_prob_list[idx]

                log_prob_df = pd.DataFrame(
                    best_log_prob.squeeze(0).T.cpu().detach().numpy(),
                    columns=alphabet.all_toks,
                )

                log_prob_df.to_csv(f"{log_prob_csv_dir}/{seq_id}.csv", index=False)

    out_name = f"{args.model_name}_T{args.temperature}"
    seq_csv_path = f"{seq_dir}/{out_name}.csv"

    seq_df_out = pd.DataFrame(seq_results)
    seq_df_out.to_csv(seq_csv_path, index=False)

    if len(seq_df_out):
        log(f"[SUMMARY] {args.model_name} | structures={len(seq_df_out)} | skipped={n_skipped} | mean_recovery={seq_df_out['mean_recovery'].mean():.4f} | best_recovery={seq_df_out['best_recovery'].mean():.4f} | perplexity={seq_df_out['perplexity'].mean():.4f}")

    log(f"File saved: {seq_csv_path}")
    log_f.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ESM-IF Inference")

    # Data
    parser.add_argument("--pdb_folder_path", type=str, required=True, help="A folder containing PDB samples to run inference")
    parser.add_argument("--partial_seq_path", type=str, default="", help="(Optional) A folder containing pdb_name.csv with indices of mask position to run inference (partially fixed backbone)")

    # Sampling
    parser.add_argument("--seed", type=int, default=42, help="Random Seed")
    parser.add_argument("--temperature", type=float, required=True, help="Sampling temperature")
    parser.add_argument("--sample_n_seq", type=int, default=5, help="Number of sequences to sample per structure")

    # System
    parser.add_argument("--device", type=str, required=True, help="Device (e.g., cpu, cuda:0)")

    # I/O
    parser.add_argument("--model_path", type=str, default="", help="Path to checkpoint to load model")
    parser.add_argument("--model_name", type=str, default=None, help="Name of the model ckpt")
    parser.add_argument("--out_dir", type=str, default="./inference/outputs", help="Path to store score.csv and log probability matrix (optional)")
    parser.add_argument("--log_file", type=str, default="./inference/logs", help="Log file path")
    parser.add_argument("--save_logprob", action="store_true", help="Save log-probability matrices for future evaluation")

    args = parser.parse_args()
    main(args)