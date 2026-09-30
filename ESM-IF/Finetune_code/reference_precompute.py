import sys, os
import argparse
import warnings
from tqdm import tqdm

import pandas as pd

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import esm
from esm.inverse_folding.util import CoordBatchConverter

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from utils import make_logger, ensure_output_paths
from model_utils import forward_logits
from dataset import ESMIFPreferenceDataset, collate_fn

def load_logits_pt(ref_path, sid, nidx, pos_seq=None, neg_seq=None):
    file_path = os.path.join(ref_path, f"{sid}.pt")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Reference logits file not found: {file_path}")
    
    data = torch.load(file_path, map_location="cpu")

    # Validate loaded data
    if pos_seq is not None:
        assert data["pos"]["seq"] == pos_seq, f"GT sequence mismatch for {sid}"
    if neg_seq is not None:
        assert data["negs"][nidx]["seq"] == neg_seq, f"Negative sequence mismatch for {sid}, index {nidx}"

    return data["pos"]["logits"], data["negs"][nidx]["logits"]

@torch.no_grad()
def save_logits_pt(output_dir, model, sid, coord, gt_seq, neg_seqs, alphabet, batch_converter, device, log):
    """
    For each Sequence_ID in the CSV, compute logits for one GT sequence and all Negative sequences
    Args:
        model: ESM-IF model
        sid: Sequence ID
        coord: np.array of shape [L, 3, 3]
        gt_seq: str, ground-truth sequence
        neg_seqs: List[str], negative sequences
        alphabet: ESM alphabet
        batch_converter: CoordBatchConverter
        device: torch device
    """
    p_logits, p_target, _ = forward_logits(model, [coord], [gt_seq], alphabet, batch_converter, device)

    pos_data = {
        "seq": gt_seq,
        "logits": p_logits.cpu().detach(),
        "target": p_target.cpu()
    }

    negs_data_list = []
    for i, n_seq in enumerate(neg_seqs):
        n_logits, n_target, _ = forward_logits(model, [coord], [n_seq], alphabet, batch_converter, device)
        
        negs_data_list.append({
            "seq": n_seq,
            "logits": n_logits.cpu().detach(),
            "target": n_target.cpu()
        })

    payload = {
        "sid": sid,
        "pos": pos_data,
        "negs": negs_data_list,
    }

    save_path = os.path.join(output_dir, f"{sid}.pt")
    torch.save(payload, save_path)
    log(f"[{sid}][Saved] {save_path} with {len(neg_seqs)} negative sequences.")

def main(args):
    log, log_f = make_logger(args.log_file)
    device = args.device if torch.cuda.is_available() else 'cpu'
    out_folder = ensure_output_paths(args.out_folder)

    # ---------- Load Data ---------
    ds = ESMIFPreferenceDataset(args.pdb_paths, args.csv_path) # item = {coords, positive_seq, negative_seq}
    
    data_loader = DataLoader(
        ds, batch_size=1, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.startswith("cuda"),
        persistent_workers=(args.num_workers > 0), collate_fn=collate_fn
    )

    # ---------- Load Model ---------
    model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    batch_converter = CoordBatchConverter(alphabet)

    # ----- Loop -----
    pbar = tqdm(data_loader, desc="Precomputing logits")
    n_saved, n_failed = 0, 0 
    for batch in pbar:
        seq_id = batch['sequence_ids'][0] # [B]
        coords = batch['coords'][0] # [B] * np.array([L, 3, 3])
        positive_seq = batch['positives'][0] # [B]
        negative_seq_all = batch['all_negatives'][0]

        try:
            save_logits_pt(out_folder, model, seq_id, coords, positive_seq, negative_seq_all, alphabet, batch_converter, device, log)
            n_saved += 1
        except Exception as e:
            log(f"[{seq_id}][Failed] {e}")
            n_failed += 1
            continue

    log(str(pbar))
    log(f"[Done] ok={n_saved} fail={n_failed}")
    log_f.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precompute logits for ESM-IF model")

    parser.add_argument("--pdb_paths", nargs="+", required=True, help="One or more directories containing Train PDB samples")
    parser.add_argument("--csv_path", type=str, required=True, help="CSV containing Train Sequence_ID, GT_Sequence, and Neg_seq_{i}")
    
    parser.add_argument("--out_folder", type=str, required=True, help="Output folder to save per-seq_id logits.pt files")

    parser.add_argument("--device", type=str, required=True, help="cuda, cpu, or cuda:<index>")

    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--log_file", type=str, default="./logs/precompute_logits.log", help="Log file path")
    args = parser.parse_args()
    main(args)