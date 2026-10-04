# Precision Inverse Folding (PIF)

Precision Inverse Folding (PIF) is a preference-based finetuning framework for protein inverse folding models (ProteinMPNN and ESM-IF) that aligns model scores with experimental fitness measurements.

---

## Repository Structure

```text
PIF/
├── Datasets/
│   ├── Amylase/
│   ├── IRED/
│   ├── TrpB/
│   ├── NucB/
│   ├── ProteinMPNN_test_set.csv
│   └── ESM-IF_test_set.json
│
├── Codes/
│   ├── esm_embeddings.py
│   └── combined_fasta.py
│
├── ProteinMPNN/
│   └── README.md
│
├── ESM-IF/
│   └── README.md
│
└── README.md
```

---

## Datasets

The `Datasets/` folder contains all four benchmark datasets used in PIF:

| Dataset  | Description                          |
| -------- | ------------------------------------ |
| Amylase  | Amylase enzyme fitness landscape     |
| IRED     | Imine reductase fitness landscape    |
| TrpB     | Tryptophan synthase fitness landscape|
| NucB     | Nucleobase-modifying enzyme (categorical activity labels) |

Each dataset folder contains the protein sequences, activity labels, and the corresponding protein structure.

The pretrained model test sets are defined in:

- **`Datasets/ProteinMPNN_test_set.csv`** — PDB structures (single-chain and multi-chain) used for evaluating the pretrained ProteinMPNN model
- **`Datasets/ESM-IF_test_set.json`** — PDB IDs used for evaluating the pretrained ESM-IF model

---

## Preprocessing

### Step 1 — Generate FASTA Files

FASTA files for each dataset split (train/validation/test) can be generated using:

```bash
python Codes/combined_fasta.py
```

The output FASTA files are used as input for ESM embedding generation and model inference.

---

### Step 2 — Generate ESM Embeddings

ESM embeddings for the respective FASTA files are generated using:

```bash
python Codes/esm_embeddings.py
```

This script generates the ESM embeddings and produces a `2_to_Many_embedding_index.csv` file at the defined output directory. This index file maps each sequence to its corresponding ESM embedding.

After generating the embeddings, provide the path to `2_to_Many_embedding_index.csv` as the `ESM_INDEX_CSV` parameter in the finetuning scripts for both ProteinMPNN and ESM-IF.

---

## Finetuning, Inference and Evaluation

Detailed instructions for finetuning, inference, and evaluation are provided separately for each model:

- **ProteinMPNN** — see [`ProteinMPNN/README.md`](https://github.com/nilufer2703/PIF/blob/main/ProteinMPNN/README.md)
- **ESM-IF** — see [`ESM-IF/README.md`](https://github.com/nilufer2703/PIF/blob/main/ESM-IF/README.md)

---

## Quick Reference

| Task                        | Script / File                          |
| --------------------------- | -------------------------------------- |
| Generate FASTA files        | `Codes/combined_fasta.py`              |
| Generate ESM embeddings     | `Codes/esm_embeddings.py`              |
| ProteinMPNN finetuning / inference / evaluation | [`ProteinMPNN/README.md`](https://github.com/nilufer2703/PIF/blob/main/ProteinMPNN/README.md) |
| ESM-IF finetuning / inference / evaluation      | [`ESM-IF/README.md`](https://github.com/nilufer2703/PIF/blob/main/ESM-IF/README.md)           |

---

## Notes

- ESM embeddings must be generated **before** running finetuning for both ProteinMPNN and ESM-IF.
- The `2_to_Many_embedding_index.csv` path must be provided as `ESM_INDEX_CSV` in the finetuning scripts.
- Dataset-specific paths and configurations are defined inside the respective shell scripts in `ProteinMPNN/Scripts/` and `ESM-IF/Scripts/`.
- NucB uses a separate categorical-label finetuning pipeline in both ProteinMPNN and ESM-IF.