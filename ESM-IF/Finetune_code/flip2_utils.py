from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import random
import torch
import os
from esm.inverse_folding.util import load_structure, extract_coords_from_structure
from utils import find_pdb_path, get_coords_and_sequence
from collections import defaultdict
from itertools import combinations

def collated_batch_to_rows(batch):
    """Convert the sppo_collate_fn output (dict of lists) into the list of
    row dicts that the pair builders expect."""
    targets = batch["targets"]
    targets = targets.tolist() if hasattr(targets, "tolist") else list(targets)

    return [
        {"sequence_id": sid, "sequence": seq, "target": float(t)}
        for sid, seq, t in zip(batch["sequence_ids"], batch["sequences"], targets)
    ]


def add_coord_noise(coords, noise_std):
    if noise_std is None or noise_std <= 0:
        return coords

    noisy_coords = []

    for c in coords:
        c = np.asarray(c, dtype=np.float32).copy()  # ensure float32
        noise = np.random.normal(
            loc=0.0,
            scale=noise_std,
            size=c.shape,
        ).astype(np.float32)                          # cast noise to float32
        noisy_coords.append(c + noise)

    return noisy_coords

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
            raise KeyError(
                f"Positive sequence missing from ESM index: "
                f"{pos_seq[:30]}..."
            )

        if neg_seq not in esm_index:
            raise KeyError(
                f"Negative sequence missing from ESM index: "
                f"{neg_seq[:30]}..."
            )

        pos_emb = torch.load(
            esm_index[pos_seq],
            map_location="cpu"
        ).float()

        neg_emb = torch.load(
            esm_index[neg_seq],
            map_location="cpu"
        ).float()

        if pos_emb.ndim != 2 or pos_emb.shape[1] != 1280:
            raise ValueError(
                f"Unexpected positive ESM shape: {tuple(pos_emb.shape)}"
            )

        if neg_emb.ndim != 2 or neg_emb.shape[1] != 1280:
            raise ValueError(
                f"Unexpected negative ESM shape: {tuple(neg_emb.shape)}"
            )

        if pos_emb.shape[0] != len(pos_seq):
            raise ValueError(
                f"Positive sequence/ESM length mismatch: "
                f"{len(pos_seq)} vs {pos_emb.shape[0]}"
            )

        if neg_emb.shape[0] != len(neg_seq):
            raise ValueError(
                f"Negative sequence/ESM length mismatch: "
                f"{len(neg_seq)} vs {neg_emb.shape[0]}"
            )

        pos_embs.append(pos_emb)
        neg_embs.append(neg_emb)

    esm_pos = torch.stack(pos_embs, dim=0).to(device)
    esm_neg = torch.stack(neg_embs, dim=0).to(device)

    return esm_pos, esm_neg
    
def preference_accuracy(logp_pos, logp_neg):
    correct = (logp_pos > logp_neg).float()
    accuracy = correct.mean()
    correct_count = correct.sum()
    return accuracy, correct_count
    
MAX_CE_LEN = 500  # adjust

def ce_collate_fn(batch):
    batch = [b for b in batch if b is not None]

    batch = [
        b for b in batch
        if len(b["coords"]) <= MAX_CE_LEN
    ]

    if len(batch) == 0:
        return None

    return {
        "sequence_ids": [b["sequence_id"] for b in batch],
        "coords": [b["coords"] for b in batch],
        "positives": [b["positive"] for b in batch],
    }
    
# def sppo_collate_fn(batch):
#     return {
#         "sequence_ids": [b["sequence_id"] for b in batch],
#         "coords": [b["coords"] for b in batch],   # list[np.ndarray]
#         "sequences": [b["sequence"] for b in batch],
#         "targets": torch.tensor([b["target"] for b in batch], dtype=torch.float32),
    # }

def sppo_collate_fn(batch):
    return {
        "sequence_ids": [b["sequence_id"] for b in batch],
        "sequences":    [b["sequence"] for b in batch],
        "targets":      torch.tensor([b["target"] for b in batch], dtype=torch.float32),
    }
    
class RecombinantNegativePool:

    def __init__(self, csv_file):
        df = pd.read_csv(csv_file)
        self.neg_sequences = (
            df["sequence"]
            .dropna()
            .astype(str)
            .tolist()
        )

        if len(self.neg_sequences) == 0:
            raise ValueError("No recombinant negative sequences found")

    def sample(self, n):
        return random.choices(self.neg_sequences, k=n)


class PositiveSequencePool:
    def __init__(self, csv_file, threshold=0.5):
        df = pd.read_csv(csv_file)

        # Keep only training rows
        if "split" in df.columns:
            # New format: sequence,target,num_mutations,split
            df = df[df["split"].astype(str).str.lower() == "train"].copy()

        elif "set" in df.columns:
            # Original format: sequence,set,validation,target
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
        df = df[df["target"] > threshold].copy()

        self.sequences = df["sequence"].dropna().astype(str).tolist()
        self.targets = df["target"].astype(float).tolist()

        if len(self.sequences) == 0:
            raise ValueError("No positive training sequences found")

    def sample(self, n):
        idxs = np.random.choice(len(self.sequences), size=n, replace=True)

        return [
            {
                "sequence": self.sequences[i],
                "target": self.targets[i],
            }
            for i in idxs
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

def build_random_recombinant_pairs(
    positive_pool,
    negative_pool,
    max_pairs,
):
    positives = positive_pool.sample(max_pairs)
    negatives = negative_pool.sample(max_pairs)

    pairs = []

    for k, (pos, neg_seq) in enumerate(zip(positives, negatives)):
        pairs.append({
            "sequence_id": f"global_positive_{k}__vs__random_recombinant_neg",
            "pos_sequence": pos["sequence"],
            "neg_sequence": neg_seq,
            "pos_target": float(pos["target"]),
            "neg_target": 0.0,
            "target_gap": float(pos["target"]),
            "neg_source": "random_recombinant_global",
            "class_label":     int(pos["target"]),  # ← add
            "neg_class_label": 0,
        })

    return pairs

def build_preference_pairs_from_batch(batch, threshold, max_pairs=None):
    sequences = batch["sequences"]
    targets = batch["targets"].detach().cpu().numpy().astype(np.float32)
    sequence_ids = batch["sequence_ids"]

    n = len(sequences)

    if n < 2:
        return []

    diff_matrix = np.abs(targets[:, None] - targets[None, :])
    upper_tri = np.triu(np.ones((n, n), dtype=bool), k=1)

    valid_pair_mask = (diff_matrix > threshold) & upper_tri
    valid_pair_indices = np.argwhere(valid_pair_mask)

    if len(valid_pair_indices) == 0:
        return []

    valid_pair_indices = valid_pair_indices.tolist()
    random.shuffle(valid_pair_indices)

    if max_pairs is None:
        max_pairs = len(valid_pair_indices)

    selected_pairs = valid_pair_indices[:max_pairs]

    paired_items = []

    for i, j in selected_pairs:
        if targets[i] > targets[j]:
            pos_idx, neg_idx = i, j
        else:
            pos_idx, neg_idx = j, i

        paired_items.append({
            "sequence_id": f"{sequence_ids[pos_idx]}__vs__{sequence_ids[neg_idx]}",
            "pos_sequence": sequences[pos_idx],
            "neg_sequence": sequences[neg_idx],
            "pos_target": float(targets[pos_idx]),
            "neg_target": float(targets[neg_idx]),
            "target_gap": float(abs(targets[pos_idx] - targets[neg_idx])),
        })

    return paired_items



class ImineReductaseDataset(Dataset):

    def __init__(
        self,
        csv_file,
        pdb_path=None,
        split="train",
        shared_coords=None,
    ):
        df = pd.read_csv(csv_file)

        # -------------------------
        # Split handling
        # -------------------------
        if "set" in df.columns and "validation" in df.columns:
            # old format:
            # sequence,target,set,validation

            if split == "train":
                df = df[
                    (df["set"].astype(str).str.lower() == "train")
                    & (df["validation"].astype(bool) == False)
                ]

            elif split in ["valid", "val", "validation"]:
                df = df[
                    (df["set"].astype(str).str.lower() == "train")
                    & (df["validation"].astype(bool) == True)
                ]

            elif split == "test":
                df = df[
                    df["set"].astype(str).str.lower() == "test"
                ]

            else:
                raise ValueError(split)

        elif "split" in df.columns:
            # new format:
            # sequence,target,num_mutations,split

            split_col = df["split"].astype(str).str.lower()

            if split == "train":
                df = df[split_col == "train"]

            elif split in ["valid", "val", "validation"]:
                df = df[
                    split_col.isin(["valid", "val", "validation"])
                ]

            elif split == "test":
                df = df[split_col == "test"]

            else:
                raise ValueError(split)

        else:
            raise KeyError(
                "Could not find split columns. Expected either "
                "('set' and 'validation') or 'split'. "
                f"Available columns: {list(df.columns)}"
            )

        self.df = df.reset_index(drop=True)

        self.shared_coords = shared_coords
        self.pdb_path = pdb_path

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        seq_id = f"imine_{idx}"

        item = {
            "sequence_id": seq_id,
            "sequence": str(row["sequence"]),
            "target": float(row["target"]),
            "coords": self.shared_coords,
        }

        # optional metadata if available
        if "num_mutations" in row.index:
            item["num_mutations"] = int(row["num_mutations"])

        return item

class UpsampledDataset(Dataset):
    def __init__(self, rows):  # ← no shared_coords needed
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        return {
            "sequence_id": row.get("sequence_id", row["sequence"]),
            "sequence":    str(row["sequence"]),
            "target":      float(row["target"]),
        }



class ESMIFCEDataset(Dataset):

    def __init__(self, pdb_folders_path, csv_file):
        self.pdb_folders_path = (
            [pdb_folders_path]
            if isinstance(pdb_folders_path, str)
            else pdb_folders_path
        )

        self.data = pd.read_csv(csv_file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        row = self.data.iloc[idx]

        seq_id = str(row["Sequence_ID"])
        gt_seq = str(row["GT_sequence"])

        try:
            pdb_name, chain_id = seq_id.split("_")

            pdb_file = f"{pdb_name}.pdb"

            fpath = find_pdb_path(
                self.pdb_folders_path,
                pdb_file
            )

            coords, _ = get_coords_and_sequence(
                fpath,
                chain_id
            )

            return {
                "sequence_id": seq_id,
                "coords": coords,
                "positive": gt_seq,
            }

        except Exception as e:

            print(
                f"[CE SKIP] {seq_id}: "
                f"{type(e).__name__}: {e}"
            )

            return None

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




def build_preference_pairs_from_batch_cat(batch_rows,max_pairs=None,):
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
                "class_label": int(pos_row["target"]),
                "neg_class_label": int(neg_row["target"]),
            }
        )

    return paired_items

def build_preference_pairs_from_batch_cat_1(batch_rows,max_pairs=None,):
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

        if int(pos_row["target"])==1 & int(neg_row["target"]==0):
            continue

        pos_id = _seq_id(pos_row)
        neg_id = _seq_id(neg_row)

        # distinct within this minibatch
        key = frozenset((pos_id, neg_id))
        if key in seen:
            continue
        seen.add(key)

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
                "class_label": int(pos_row["target"]),
                "neg_class_label": int(neg_row["target"]),
            }
        )

    return paired_items