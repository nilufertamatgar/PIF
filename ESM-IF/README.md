# Precision Inverse Folding (PIF) — ESM-IF

This directory contains the **ESM-IF implementation of Precision Inverse Folding (PIF)**.

The ESM-IF pipeline includes:

* ESM-IF environment setup
* Preference-based model finetuning
* Sequence inference and scoring
* Sampling from pretrained ESM-IF models
* Evaluation using Top-K metrics, AUROC, sequence recovery and perplexity

The **preprocessing procedures and dataset descriptions** are documented separately in the main PIF README, as these components are shared across the ProteinMPNN and ESM-IF implementations.

---

## Directory Structure

```text
ESM-IF/
├── Scripts/
│   ├── PIF.sh
│   ├── PIF_classi.sh
│   ├── PIF_Inference.sh
│   ├── PIF_Inference_classi.sh
│   └── sample.sh
│
├── Finetune_codes/
│   ├── PIF.py
│   └── PIF_classi.py
│
├── auxiliary_codes/
│   └── rec_plex.py
│
├── Evaluation/
│   └── ...
│
└── README.md
```

---

## 1. Environment Setup

The ESM-IF implementation uses the Conda environment specified in:

```text
inverse_env.yml
```

Create the environment using:

```bash
conda env create -f inverse_env.yml
```

Activate the environment:

```bash
conda activate inverse
```

The environment contains the dependencies required for ESM-IF, model finetuning, ESM-based FiLM conditioning, inference, and evaluation.

---

## 2. Finetuning

The ESM-IF implementation provides two finetuning pipelines.

### 2.1 Amylase, IRED and TrpB

The finetuning pipeline for **Amylase, IRED, and TrpB** is:

```text
/PIF/ESM-IF/Scripts/PIF.sh
```

Run the finetuning pipeline using:

```bash
bash /PIF/ESM-IF/Scripts/PIF.sh
```

The script launches:

```text
/PIF/ESM-IF/Finetune_codes/PIF.py
```

The finetuning pipeline supports:

* Preference-based finetuning
* Pairwise preference optimization
* Masked SPPO (`mask_sppo`)
* ESM-based FiLM conditioning
* Synthetic negative examples
* Backbone coordinate noise augmentation
* On-the-fly preference pair generation
* Real negative sequence pairs
* Model checkpointing with best model saving
* Experiment logging

The dataset-specific parameters configured inside `PIF.sh` include:

* Training CSV (`--sppo_csv`)
* Real negative CSV (`--real_negative_csv`)
* PDB structure path (`--sppo_pdb_path`) and chain ID (`--sppo_chain_id`)
* ESM embedding index (`--esm_index_csv`)
* CE training corpus (`--ce_train_csv`, `--ce_train_pdb_paths`)
* Reference precomputed paths (`--train_ref_path`, `--valid_ref_path`)
* Learning rate, beta, loss name, epochs, batch sizes

The same pipeline is used for:

* **Amylase**
* **IRED**
* **TrpB**

with dataset-specific configurations.

---

### 2.2 NucB — Categorical Labels

NucB uses a separate finetuning pipeline because its activity information is represented using **categorical labels**.

The finetuning script is:

```text
/PIF/ESM-IF/Scripts/PIF_classi.sh
```

Run:

```bash
bash /PIF/ESM-IF/Scripts/PIF_classi.sh
```

The script launches:

```text
/PIF/ESM-IF/Finetune_codes/PIF_classi.py
```

The NucB pipeline uses a classification-aware finetuning setup while retaining the ESM-IF inverse-folding framework. Dataset-specific parameters and training configurations are defined inside `PIF_classi.sh`.

---

## 3. Inference

Inference is used to score protein sequences conditioned on their corresponding protein structures using the trained or pretrained ESM-IF models. Scores are output as CSV files under a `chain_<ID>/` subfolder in the specified output directory.

### 3.1 Amylase, IRED and TrpB

The inference script for **Amylase, IRED, and TrpB** is:

```text
/PIF/ESM-IF/Scripts/PIF_Inference.sh
```

Run:

```bash
bash /PIF/ESM-IF/Scripts/PIF_Inference.sh
```

The inference configuration includes:

* ESM-IF model checkpoint path
* Target PDB structure and chain ID
* FASTA sequences to be scored (train/validation/test splits)
* ESM-based FiLM conditioning flag and ESM embedding index
* ESM dimension and FiLM type
* Output directory and log file
* Device

For each split, the corresponding FASTA file is processed and the sequence scores are written to:

```text
{BASE_DIR}/{MODEL_NAME}/{SPLIT}/chain_{CHAIN}/
```

---

### 3.2 NucB — Categorical Labels

NucB uses a separate inference pipeline corresponding to its categorical-label finetuning setup.

The inference script is:

```text
/PIF/ESM-IF/Scripts/PIF_Inference_classi.sh
```

Run:

```bash
bash /PIF/ESM-IF/Scripts/PIF_Inference_classi.sh
```

The script contains the configuration required to perform inference using the categorical-label NucB ESM-IF model.

---

## 4. Sampling from Pretrained ESM-IF

The repository provides a script for sampling sequences using the **pretrained ESM-IF model** for sequence recovery evaluation.

The sampling script is:

```text
/PIF/ESM-IF/Scripts/sample.sh
```

Run:

```bash
bash /PIF/ESM-IF/Scripts/sample.sh
```

The PDB structures used for the ESM-IF sequence-recovery test set are specified in:

```text
/PIF/Datasets/ESM-IF_test_set.json
```

This JSON file defines the PDB IDs used for evaluating sequence recovery from the pretrained ESM-IF model.

---

## 5. Evaluation

Evaluation codes are provided in:

```text
/PIF/ESM-IF/Evaluation/
```

The evaluation pipeline includes:

* **Top-K metrics**
* **AUROC (Area Under the Receiver Operating Characteristic Curve)**
* **Sequence Recovery and Perplexity**

---

### 5.1 Sequence Recovery and Perplexity

Sequence recovery and perplexity for the test set can be evaluated using:

```text
/PIF/ESM-IF/auxiliary_codes/rec_plex.py
```

Run:

```bash
python /PIF/ESM-IF/auxiliary_codes/rec_plex.py
```

This script evaluates:

* **Sequence Recovery** — the fraction of residues correctly predicted by the model
* **Perplexity** — a measure of how well the model predicts the test sequences given their structures

These metrics are computed on the test set sequences using the trained or pretrained ESM-IF model.

---

## 6. Workflow

The overall ESM-IF workflow is:

```text
                 Protein Structures
                        │
                        ▼
                  ESM-IF Setup
                        │
                        ▼
                  Finetuning
                        │
             ┌──────────┴──────────┐
             │                     │
             ▼                     ▼
      Amylase/IRED/TrpB           NucB
         PIF.sh               PIF_classi.sh
             │                     │
             └──────────┬──────────┘
                        ▼
                    Inference
                        │
             ┌──────────┴──────────┐
             │                     │
             ▼                     ▼
     PIF_Inference.sh    PIF_Inference_classi.sh
             │                     │
             └──────────┬──────────┘
                        ▼
                  Sequence Scores
               (chain_<ID>/*.csv)
                        │
                        ▼
                    Evaluation
               ┌────────┴────────┐
               ▼                 ▼
            Top-K              AUROC
                        │
                        ▼
           Sequence Recovery & Perplexity
            auxiliary_codes/rec_plex.py
```

A separate workflow is available for pretrained ESM-IF test set's sequence sampling:

```text
    Model
       │
       ▼
   sample.sh
       │
       ▼
Generated Sequences
       │
       ▼
Sequence Recovery Evaluation
```

---

## 7. Quick Reference

| Task                            | Dataset / Model      | Script                              |
| ------------------------------- | -------------------- | ----------------------------------- |
| Environment setup               | ESM-IF               | `inverse_env.yml`                   |
| Finetuning                      | Amylase, IRED, TrpB  | `Scripts/PIF.sh`                    |
| Finetuning                      | NucB                 | `Scripts/PIF_classi.sh`             |
| Inference / scoring             | Amylase, IRED, TrpB  | `Scripts/PIF_Inference.sh`          |
| Inference / scoring             | NucB                 | `Scripts/PIF_Inference_classi.sh`   |
| Pretrained model sampling       | ESM-IF               | `Scripts/sample.sh`                 |
| Evaluation                      | ESM-IF               | `Evaluation/`                       |
| Sequence recovery & perplexity  | ESM-IF               | `auxiliary_codes/rec_plex.py`       |

---

## Notes

* Dataset preprocessing and dataset descriptions are documented in the **main PIF README**.
* Dataset-specific paths and experimental configurations are defined in the corresponding shell scripts.
* The ESM-IF implementation uses ESM embeddings for ESM-FiLM conditioning where configured.
* NucB uses a separate categorical-label training and inference pipeline.
* Inference outputs are written to `chain_<ID>/` subfolders as CSV files containing sequence scores.
* Model checkpoints, large datasets, and generated outputs are not necessarily included in the repository and should be configured according to the local environment.