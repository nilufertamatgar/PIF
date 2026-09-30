from __future__ import print_function
import json, time, os, sys, glob
import shutil
import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.data.dataset import random_split, Subset
import torch.utils
import torch.utils.checkpoint

import copy
import torch.nn as nn
import torch.nn.functional as F
import random
import itertools
from itertools import combinations
from collections import defaultdict


import logging
import numpy as np
import torch
import random



import logging
import numpy as np
import torch
import random      

import random
import pandas as pd


class PositiveSequencePool:
    def __init__(self, csv_file, positive_threshold=0.5):
        df = pd.read_csv(csv_file)

        if "sequence" not in df.columns:
            raise KeyError(f"'sequence' column not found in {csv_file}")

        if "target" not in df.columns:
            raise KeyError(f"'target' column not found in {csv_file}")

        # Keep only training rows
        if "split" in df.columns:
            # New format:
            # sequence,target,num_mutations,split
            df = df[
                df["split"].astype(str).str.lower() == "train"
            ].copy()

        elif "set" in df.columns:
            # Original format:
            # sequence,set,validation,target
            df = df[
                (df["set"].astype(str).str.lower() == "train") &
                (~df["validation"].astype(bool))
            ].copy()

        else:
            raise ValueError(
                f"Could not find either 'split' or 'set' column. "
                f"Available columns: {list(df.columns)}"
            )

        # Keep only positive sequences
        df = df[df["target"].astype(float) >= positive_threshold].copy()

        if len(df) == 0:
            raise ValueError(
                f"No positive training sequences found with target >= {positive_threshold}"
            )

        self.sequences = df["sequence"].dropna().astype(str).tolist()
        self.targets = df["target"].astype(float).tolist()

    def sample(self, n):
        return [
            {
                "sequence": self.sequences[i],
                "target": self.targets[i],
            }
            for i in random.choices(range(len(self.sequences)), k=n)
        ]

class PositiveSequencePoolTopQuantile:
    def __init__(self, csv_file, top_fraction=0.05):
        df = pd.read_csv(csv_file)

        if "sequence" not in df.columns:
            raise KeyError(f"'sequence' column not found in {csv_file}")
        if "target" not in df.columns:
            raise KeyError(f"'target' column not found in {csv_file}")

        # Keep only training rows (same logic as the threshold version)
        if "split" in df.columns:
            df = df[df["split"].astype(str).str.lower() == "train"].copy()
        elif "set" in df.columns:
            df = df[
                (df["set"].astype(str).str.lower() == "train") &
                (~df["validation"].astype(bool))
            ].copy()
        else:
            raise ValueError(
                f"Could not find either 'split' or 'set' column. "
                f"Available columns: {list(df.columns)}"
            )

        df["target"] = df["target"].astype(float)

        # Compute the quantile threshold on the TRAINING split only
        # quantile(0.85) => value below which 85% of targets fall,
        # so target >= this keeps the top 15%.
        pos_threshold = df["target"].quantile(1.0 - top_fraction)

        df = df[df["target"] >= pos_threshold].copy()

        if len(df) == 0:
            raise ValueError(
                f"No positive training sequences found in top {top_fraction*100:.0f}% "
                f"(threshold target >= {pos_threshold:.4f})"
            )

        self.sequences = df["sequence"].dropna().astype(str).tolist()
        self.targets = df["target"].astype(float).tolist()
        self.pos_threshold = float(pos_threshold)   # exposed for logging

    def sample(self, n):
        return [
            {
                "sequence": self.sequences[i],
                "target": self.targets[i],
            }
            for i in random.choices(range(len(self.sequences)), k=n)
        ]


class NegativeSequencePool:
    def __init__(self, csv_file):
        df = pd.read_csv(csv_file)

        if "sequence" not in df.columns:
            raise KeyError(f"'sequence' column not found in {csv_file}")

        self.sequences = df["sequence"].dropna().astype(str).tolist()

        if len(self.sequences) == 0:
            raise ValueError(f"No negative sequences found in {csv_file}")

    def sample(self, n):
        return random.choices(self.sequences, k=n)


def build_random_real_pairs(positive_pool,negative_pool,num_real_pairs,pdb_id,relevance=None):
    if num_real_pairs <= 0:
        return []

    positives = positive_pool.sample(num_real_pairs)
    negatives = negative_pool.sample(num_real_pairs)

    real_pairs = []

    for i, (pos_item, neg_seq) in enumerate(zip(positives, negatives)):

        pos_seq_id = pos_item.get("sequence_id", f"random_pos_{i}")
        neg_seq_id = f"random_real_neg_{i}"

        if relevance is not None:
            w, r_pos, r_neg = relevance.pair_weight(
                float(pos_item["target"]), 0.0, neg_is_active=False,
            )
        else:
            w, r_pos, r_neg = 1.0, float("nan"), float("nan")

        real_pairs.append({
            "pair_id": f"{pos_seq_id}__vs__{neg_seq_id}",
            "pdb_id": pdb_id,

            "pos_sequence": pos_item["sequence"],
            "neg_sequence": neg_seq,

            "pos_target": float(pos_item["target"]),
            "neg_target": 0.0,
            "target_gap": float(pos_item["target"]),

            "pos_sequence_id": pos_seq_id,
            "neg_sequence_id": neg_seq_id,

            "neg_source": "random_real_negative",
            "r_pos": r_pos,
            "r_neg": r_neg,
            "pair_weight": w,
            "class_label": int(pos_item["target"]),  
            "neg_class_label": 0,    
        })

    return real_pairs
    

def load_esm_index(index_csv):
    df = pd.read_csv(index_csv)

    required = {"sequence", "esm_path"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing columns in ESM index: {missing}")

    return {
        str(row["sequence"]).strip(): str(row["esm_path"])
        for _, row in df.iterrows()
    }


def load_pair_esm_embeddings(pair_items, esm_index, device):
    pos_embs = []
    neg_embs = []

    for pair in pair_items:
        pos_seq = str(pair["pos_sequence"]).strip()
        neg_seq = str(pair["neg_sequence"]).strip()

        if pos_seq not in esm_index:
            raise KeyError(f"Positive sequence missing from ESM index: {pos_seq[:30]}...")

        if neg_seq not in esm_index:
            raise KeyError(f"Negative sequence missing from ESM index: {neg_seq[:30]}...")

        pos_emb = torch.load(esm_index[pos_seq], map_location="cpu").float()
        neg_emb = torch.load(esm_index[neg_seq], map_location="cpu").float()

        pos_embs.append(pos_emb)
        neg_embs.append(neg_emb)

    esm_pos = torch.stack(pos_embs, dim=0).to(device)
    esm_neg = torch.stack(neg_embs, dim=0).to(device)

    return esm_pos, esm_neg

def get_film_gate_values(model):
    m = model.module if hasattr(model, "module") else model

    if not hasattr(m, "film_gate"):
        return None, None

    raw = m.film_gate.detach().cpu().item()
    sigmoid = torch.sigmoid(m.film_gate).detach().cpu().item()

    return raw, sigmoid




def load_single_esm(seq, esm_index, device, batch_size=1):
    seq = str(seq).strip()

    if seq not in esm_index:
        raise KeyError(f"Sequence not found in ESM index: {seq[:50]}...")

    emb = torch.load(esm_index[seq], map_location="cpu").float()  # [L,1280]
    emb = emb.unsqueeze(0).repeat(batch_size, 1, 1).to(device)    # [B,L,1280]
    return emb

ALPHABET = 'ACDEFGHIKLMNPQRSTVWYX'
_AA_TO_IDX = {a: i for i, a in enumerate(ALPHABET)}


def seqs_to_S(seqs, L, device):
    """[B, L] token tensor built directly from sequence strings.

    Valid only when the batch shares one single-chain backbone, so that
    featurize's chain concatenation is the identity.
    """
    B = len(seqs)
    S = np.zeros((B, L), dtype=np.int64)
    for i, s in enumerate(seqs):
        if len(s) != L:
            raise ValueError(f"seq {i} has length {len(s)}, expected {L}")
        S[i, :] = [_AA_TO_IDX.get(a, _AA_TO_IDX['X']) for a in s]
    return torch.from_numpy(S).to(device)


def mask_sppo_loss_per_pair(logp_pos, logp_neg, logp_ref_pos, logp_ref_neg,
                            S_pos, S_neg, mask, beta):
    """Same as mask_sppo_loss but returns [B] instead of a scalar,
    so per-pair weights can be applied before reduction."""
    diff_mask = (S_pos != S_neg).float() * mask
    mask_sum = torch.clamp(diff_mask.sum(dim=1), min=1.0)

    lp_pos = (logp_pos * diff_mask).sum(dim=1) / mask_sum
    lp_neg = (logp_neg * diff_mask).sum(dim=1) / mask_sum
    lp_ref_pos = (logp_ref_pos * diff_mask).sum(dim=1) / mask_sum
    lp_ref_neg = (logp_ref_neg * diff_mask).sum(dim=1) / mask_sum

    a = beta * (lp_pos - lp_ref_pos)
    b = beta * (lp_neg - lp_ref_neg)
    return (a - 0.5) ** 2 + (b + 0.5) ** 2          # [B]

def full_sppo_loss_per_pair(logp_pos, logp_neg, logp_ref_pos, logp_ref_neg,S_pos, S_neg, mask, beta):
    """Full-sequence SPPO loss, returning [B] instead of a scalar.
    """
    full_mask = mask
    mask_sum = torch.clamp(full_mask.sum(dim=1), min=1.0)

    lp_pos = (logp_pos * full_mask).sum(dim=1) / mask_sum
    lp_neg = (logp_neg * full_mask).sum(dim=1) / mask_sum
    lp_ref_pos = (logp_ref_pos * full_mask).sum(dim=1) / mask_sum
    lp_ref_neg = (logp_ref_neg * full_mask).sum(dim=1) / mask_sum

    a = beta * (lp_pos - lp_ref_pos)
    b = beta * (lp_neg - lp_ref_neg)
    return (a - 0.5) ** 2 + (b + 0.5) ** 2          # [B]


def sppo_loss_per_pair(logp_pos, logp_neg, logp_ref_pos, logp_ref_neg,S_pos, S_neg, mask, beta, loss_name="mask_sppo"):
    """Dispatch to the masked or full-sequence per-pair SPPO loss."""
    if str(loss_name).startswith("mask"):
        return mask_sppo_loss_per_pair(logp_pos, logp_neg, logp_ref_pos,logp_ref_neg, S_pos, S_neg, mask, beta)
                                       
    return full_sppo_loss_per_pair(logp_pos, logp_neg, logp_ref_pos,
                                   logp_ref_neg, S_pos, S_neg, mask, beta)


def compute_pair_metrics_batched(logp_pos, logp_neg, logp_ref_pos, logp_ref_neg,
                                 S_pos, S_neg, mask_for_loss):
    """Per-pair metrics as numpy arrays of length B."""
    def _mm(x, m):
        return (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

    full_mask = mask_for_loss
    crit_mask = (S_pos != S_neg).float() * mask_for_loss
    has_crit = (crit_mask.sum(dim=1) > 0).float()

    pol_full = _mm(logp_pos, full_mask) - _mm(logp_neg, full_mask)
    ref_full = _mm(logp_ref_pos, full_mask) - _mm(logp_ref_neg, full_mask)

    pol_crit = (_mm(logp_pos, crit_mask) - _mm(logp_neg, crit_mask)) * has_crit
    ref_crit = (_mm(logp_ref_pos, crit_mask) - _mm(logp_ref_neg, crit_mask)) * has_crit

    pol_full = pol_full.detach().cpu().numpy()
    ref_full = ref_full.detach().cpu().numpy()
    pol_crit = pol_crit.detach().cpu().numpy()
    ref_crit = ref_crit.detach().cpu().numpy()

    return {
        "policy_full_margin": pol_full,
        "ref_full_margin": ref_full,
        "policy_critical_margin": pol_crit,
        "ref_critical_margin": ref_crit,
        "policy_full_correct": (pol_full > 0.0).astype(float),
        "ref_full_correct": (ref_full > 0.0).astype(float),
        "policy_critical_correct": (pol_crit > 0.0).astype(float),
        "ref_critical_correct": (ref_crit > 0.0).astype(float),
    }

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
            }
        )

    return paired_items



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