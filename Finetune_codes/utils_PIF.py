import argparse
import copy
import csv
import glob
import json
import logging
import math
import os
import os.path
import queue
import random
import shutil
import subprocess
import sys
import time
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm 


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


def mask_sppo_loss(logp_pos, logp_neg, logp_ref_pos, logp_ref_neg, S_pos, S_neg, mask, beta):
    """
    Masked SPPO loss — focuses only on differing residues between positive and negative sequences.
    """
    diff_mask_ = (S_pos != S_neg).float()  # [B, L]
    diff_mask = diff_mask_*mask
    mask_sum = diff_mask.sum(dim=1)  # [B, 1]
    mask_sum = torch.clamp(mask_sum, min=1.0)

    logp_pos_masked = (logp_pos * diff_mask).sum(dim=1)/ mask_sum
    logp_neg_masked = (logp_neg * diff_mask).sum(dim=1)/ mask_sum
    logp_ref_pos_masked = (logp_ref_pos * diff_mask).sum(dim=1)/ mask_sum
    logp_ref_neg_masked = (logp_ref_neg * diff_mask).sum(dim=1)/ mask_sum 
    

    a = beta * (logp_pos_masked - logp_ref_pos_masked)
    b = beta * (logp_neg_masked - logp_ref_neg_masked)

    loss = (a - 0.5) ** 2 + (b + 0.5) ** 2

    return loss.mean()

def full_sppo_loss(logp_pos, logp_neg, logp_ref_pos, logp_ref_neg,S_pos, S_neg, mask, beta):
    """Full-sequence SPPO loss — averages over every valid residue.
    """
    full_mask = mask
    mask_sum = torch.clamp(full_mask.sum(dim=1), min=1.0)

    logp_pos_masked = (logp_pos * full_mask).sum(dim=1) / mask_sum
    logp_neg_masked = (logp_neg * full_mask).sum(dim=1) / mask_sum
    logp_ref_pos_masked = (logp_ref_pos * full_mask).sum(dim=1) / mask_sum
    logp_ref_neg_masked = (logp_ref_neg * full_mask).sum(dim=1) / mask_sum

    a = beta * (logp_pos_masked - logp_ref_pos_masked)
    b = beta * (logp_neg_masked - logp_ref_neg_masked)

    loss = (a - 0.5) ** 2 + (b + 0.5) ** 2

    return loss.mean()


def preference_sppo_loss(logp_pos, logp_neg, logp_ref_pos, logp_ref_neg,S_pos, S_neg, mask, beta, loss_name="mask_sppo"):
    """loss_name starting with 'mask' -> differing residues only."""
    if str(loss_name).startswith("mask"):
        return mask_sppo_loss(logp_pos, logp_neg, logp_ref_pos, logp_ref_neg,S_pos, S_neg, mask, beta)

    return full_sppo_loss(logp_pos, logp_neg, logp_ref_pos, logp_ref_neg,S_pos, S_neg, mask, beta)


def ce_nll_loss(S,logp_all,mask,):
    return cross_entropy_loss(S, logp_all, mask)

def add_backbone_noise_to_X(X, noise_std):
    if noise_std is None or noise_std <= 0:
        return X

    noise = torch.randn_like(X) * noise_std
    return X + noise

def model_log_prob_per_res(model, X, S, mask, chain_M, residue_idx, chain_encoding_all,esm_emb=None,):
    logp_probs_all = model(X, S, mask, chain_M, residue_idx, chain_encoding_all,esm_emb=esm_emb,)  # [B, L, 21]
    logp_seq = logp_probs_all.gather(-1, S.unsqueeze(-1)).squeeze(-1)  # [B, L]
    return logp_seq ,logp_probs_all

def parse_boolish(value):
    if isinstance(value, bool):
        return value

    value = str(value).strip().lower()

    return value in {"true","1","yes","y","t",}

def setup_logger(logfile):
    """Setup logging to both file and console"""
    logger = logging.getLogger("SPPO_ProteinMPNN")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(logfile)
    fh.setFormatter(formatter)
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger

def build_proteinmpnn_preference_pairs_from_batch(batch_rows,threshold,max_pairs=None,relevance=None):
    if len(batch_rows) < 2:
        return []
    targets = np.array([float(row["target"]) for row in batch_rows],dtype=np.float32,)
    diff_matrix = np.abs(targets[:, None] - targets[None, :])
    upper_tri = np.triu(np.ones((len(batch_rows), len(batch_rows)), dtype=bool),k=1,)

    valid_pair_mask = (diff_matrix > threshold) & upper_tri
    valid_pair_indices = np.argwhere(valid_pair_mask)

    if len(valid_pair_indices) == 0:
        return []

    valid_pair_indices = valid_pair_indices.tolist()
    random.shuffle(valid_pair_indices)

    if max_pairs is None:
        max_pairs = len(batch_rows)

    selected_pairs = valid_pair_indices[:max_pairs]
    paired_items = []
    for i, j in selected_pairs:
        row_i = batch_rows[i]
        row_j = batch_rows[j]

        if float(row_i["target"]) > float(row_j["target"]):
            pos_row = row_i
            neg_row = row_j
        else:
            pos_row = row_j
            neg_row = row_i

        if relevance is not None:
            w, r_pos, r_neg = relevance.pair_weight(
                float(pos_row["target"]), float(neg_row["target"]),
                neg_is_active=True,
            )
        else:
            w, r_pos, r_neg = 1.0, float("nan"), float("nan")                   
        paired_items.append(
            {
                "pair_id": f"{pos_row['sequence_id']}__vs__{neg_row['sequence_id']}",
                "pdb_id": pos_row["pdb_id"],
                "pos_sequence": pos_row["sequence"],
                "neg_sequence": neg_row["sequence"],
                "pos_target": float(pos_row["target"]),
                "neg_target": float(neg_row["target"]),
                "target_gap": abs(float(pos_row["target"]) - float(neg_row["target"])),
                "pos_sequence_id": pos_row["sequence_id"],
                "neg_sequence_id": neg_row["sequence_id"],
                "neg_source": "on_the_fly",
                "r_pos": r_pos,
                "r_neg": r_neg,
                "pair_weight": w,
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


def masked_mean_score(logp, mask):
    denom = torch.clamp(mask.sum(dim=1), min=1.0)
    return ((logp * mask).sum(dim=1) / denom).mean()


def compute_pair_metrics(logp_pos, logp_neg, logp_ref_pos, logp_ref_neg, S_pos, S_neg, mask_for_loss):
    full_mask = mask_for_loss
    critical_mask = ((S_pos != S_neg).float() * mask_for_loss)

    policy_full_pos = masked_mean_score(logp_pos, full_mask)
    policy_full_neg = masked_mean_score(logp_neg, full_mask)
    ref_full_pos = masked_mean_score(logp_ref_pos, full_mask)
    ref_full_neg = masked_mean_score(logp_ref_neg, full_mask)

    policy_full_margin = policy_full_pos - policy_full_neg
    ref_full_margin = ref_full_pos - ref_full_neg

    if critical_mask.sum().item() > 0:
        policy_critical_pos = masked_mean_score(logp_pos, critical_mask)
        policy_critical_neg = masked_mean_score(logp_neg, critical_mask)
        ref_critical_pos = masked_mean_score(logp_ref_pos, critical_mask)
        ref_critical_neg = masked_mean_score(logp_ref_neg, critical_mask)

        policy_critical_margin = policy_critical_pos - policy_critical_neg
        ref_critical_margin = ref_critical_pos - ref_critical_neg
    else:
        policy_critical_margin = torch.zeros((), device=logp_pos.device)
        ref_critical_margin = torch.zeros((), device=logp_pos.device)

    return {
        "policy_full_margin": float(policy_full_margin.detach().item()),
        "ref_full_margin": float(ref_full_margin.detach().item()),
        "policy_critical_margin": float(policy_critical_margin.detach().item()),
        "ref_critical_margin": float(ref_critical_margin.detach().item()),
        "policy_full_correct": float(policy_full_margin.detach().item() > 0.0),
        "ref_full_correct": float(ref_full_margin.detach().item() > 0.0),
        "policy_critical_correct": float(policy_critical_margin.detach().item() > 0.0),
        "ref_critical_correct": float(ref_critical_margin.detach().item() > 0.0),
    }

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