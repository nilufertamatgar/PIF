# Precision Inverse Folding (PIF) — ProteinMPNN

This directory contains the **ProteinMPNN implementation of Precision Inverse Folding (PIF)**.

The ProteinMPNN pipeline includes:

* ProteinMPNN environment setup
* Preference-based model finetuning
* Sequence inference and scoring
* Sampling from pretrained ProteinMPNN models test set
* Evaluation using Top-K metrics and AUROC

The **preprocessing procedures and dataset descriptions** are documented separately in the main PIF README, as these components are shared across the ProteinMPNN and ESM-IF implementations.

---

## Directory Structure

```text
ProteinMPNN/
├── Scripts/
│   ├── PIF.sh
│   ├── PIF_classi.sh
│   ├── Inference.sh
│   ├── Inference_classi.sh
│   └── sample.sh
│
├── Finetune_codes/
│   ├── Finetune_PIF.py
│   ├── FiLM_proteinMPNN_run.py
│   └── ...
│
├── Evaluation/
│   └── ...
│
└── ...
```

---

## 1. Environment Setup

The ProteinMPNN implementation uses the Conda environment specified in:

```text
mlfold_env.yml
```

Create the environment using:

```bash
conda env create -f mlfold_env.yml
```

Activate the environment:

```bash
conda activate mlfold
```

The environment contains the dependencies required for ProteinMPNN, model finetuning, ESM-based conditioning, inference, and evaluation.

---

## 2. Finetuning

The ProteinMPNN implementation provides two finetuning pipelines.

### 2.1 Amylase, IRED and TrpB

The finetuning pipeline for **Amylase, IRED, and TrpB** is:

```text
/PIF/ProteinMPNN/Scripts/PIF.sh
```

Run the finetuning pipeline using:

```bash
bash /PIF/ProteinMPNN/Scripts/PIF.sh
```

The script launches:

```text
/PIF/ProteinMPNN/Finetune_codes/Finetune_PIF.py
```

The finetuning pipeline supports:

* Preference-based finetuning
* Pairwise preference optimization
* Masked SPPO (`mask_sppo`)
* ESM-based FiLM conditioning
* Synthetic negative examples
* Backbone noise augmentation
* On-the-fly preference pair generation
* Model checkpointing
* Experiment logging

The dataset-specific parameters, structures, training CSVs, ESM embeddings, model hyperparameters, and output directories are configured inside `PIF.sh`.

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
/PIF/ProteinMPNN/Scripts/PIF_classi.sh
```

Run:

```bash
bash /PIF/ProteinMPNN/Scripts/PIF_classi.sh
```

The NucB pipeline uses a classification-aware finetuning setup while retaining the ProteinMPNN inverse-folding framework.

Dataset-specific parameters and training configurations are defined inside `PIF_classi.sh`.

---

## 3. Inference

Inference is used to score protein sequences conditioned on their corresponding protein structures using the trained or pretrained ProteinMPNN models.

### 3.1 Amylase, IRED and TrpB

The inference script for **Amylase, IRED, and TrpB** is:

```text
/PIF/ProteinMPNN/Scripts/Inference.sh
```

Run:

```bash
bash /PIF/ProteinMPNN/Scripts/Inference.sh
```

The script uses:

```text
/PIF/ProteinMPNN/Finetune_codes/FiLM_proteinMPNN_run.py
```

to perform sequence scoring.

The inference configuration includes:

* ProteinMPNN model weights
* Target PDB structure
* Chains to be designed
* FASTA sequences to be scored
* ESM-based FiLM conditioning
* ESM embedding information
* Wild-type sequence
* Sampling temperature
* Random seed
* Output directory

The script can score sequences from:

```text
Test
Train
Validation
```

For each split, the corresponding FASTA file is processed and the sequence scores are written to the specified output directory.

---

### 3.2 NucB — Categorical Labels

NucB uses a separate inference pipeline corresponding to its categorical-label finetuning setup.

The inference script is:

```text
/PIF/ProteinMPNN/Scripts/Inference_classi.sh
```

Run:

```bash
bash /PIF/ProteinMPNN/Scripts/Inference_classi.sh
```

The script contains the configuration required to perform inference using the categorical-label NucB model.

---

## 4. Sampling from Pretrained ProteinMPNN

The repository also provides a script for sampling sequences using the **pretrained ProteinMPNN models**.

The sampling script is:

```text
/PIF/ProteinMPNN/Scripts/sample.sh
```

Run:

```bash
bash /PIF/ProteinMPNN/Scripts/sample.sh
```

The single-chain and multi-chain PDB structures used for the ProteinMPNN sequence-recovery test set are specified in:

```text
/PIF/Datasets/ProteinMPNN_seq_rec_set.csv
```

This file defines the structures used for evaluating sequence recovery from pretrained ProteinMPNN models.

---

## 5. Evaluation

Evaluation codes are provided in:

```text
/PIF/ProteinMPNN/Evaluation/
```

The evaluation pipeline includes:

* **Top-K metrics**
* **AUROC (Area Under the Receiver Operating Characteristic Curve)**
* **SEQUENCE_RECOVERY AND PERPLEXITY**

These metrics are used to evaluate sequence ranking and model performance across the different ProteinMPNN experiments.

---

## 6. Workflow

The overall ProteinMPNN workflow is:

```text
                 Protein Structures
                        │
                        ▼
                ProteinMPNN Setup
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
       Inference.sh       Inference_classi.sh
             │                     │
             └──────────┬──────────┘
                        ▼
                  Sequence Scores
                        │
                        ▼
                    Evaluation
                  ┌─────┴─────┐
                  ▼           ▼
                Top-K        AUROC
```

A separate workflow is available for pretrained ProteinMPNN sequence sampling:

```text
Pretrained ProteinMPNN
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

| Task                      | Dataset / Model     | Script                        |
| ------------------------- | ------------------- | ----------------------------- |
| Environment setup         | ProteinMPNN         | `mlfold_env.yml`              |
| Finetuning                | Amylase, IRED, TrpB | `Scripts/PIF.sh`              |
| Finetuning                | NucB                | `Scripts/PIF_classi.sh`       |
| Inference / scoring       | Amylase, IRED, TrpB | `Scripts/Inference.sh`        |
| Inference / scoring       | NucB                | `Scripts/Inference_classi.sh` |
| Pretrained model sampling | ProteinMPNN         | `Scripts/sample.sh`           |
| Evaluation                | ProteinMPNN         | `Evaluation/`                 |

---

## Notes

* Dataset preprocessing and dataset descriptions are documented in the **main PIF README**.
* Dataset-specific paths and experimental configurations are defined in the corresponding shell scripts.
* The ProteinMPNN implementation uses ESM embeddings for ESM-FiLM conditioning where configured.
* NucB uses a separate categorical-label training and inference pipeline.
* Model checkpoints, large datasets, and generated outputs are not necessarily included in the repository and should be configured according to the local environment.
