#!/bin/bash
#SBATCH -p gpu
#SBATCH --mem=32g
#SBATCH --gres=gpu:rtx2080:1
#SBATCH -c 4
#SBATCH --output=base_score_only.out

set -euo pipefail

DATASET="NucB"

PDB_PATH="/PIF/Datasets/${DATASET}/input_pdb/1UA7.pdb" #Amylase .. replace with the respective PDB file for other datasets


CHAINS_TO_DESIGN="A"

MODEL_WEIGHTS="/dapustor/nilufer/ProteinMPNN/vanilla_model_weights" # change this based on the models weights
MODEL_NAME="v_48_020"

ESM_FILM_TYPE="mlp"  # Options: mlp, attn_pool

ESM_INDEX_CSV="ProteinMPNN/esm_emb/layer33/${DATASET}/2_to_Many_embedding_index.csv"


ESM_DIM=1280
WT_FASTA="/PIF/Datasets/${DATASET}/csvs/wt_seq.fa"

# One multi-sequence FASTA per split
FASTA_FILES=(
  "PIF/ProteinMPNN/esm_emb/${DATASET}_fastas/test.fa"
  "PIF/ProteinMPNN/esm_emb/${DATASET}_fastas/train.fa"
  "PIF/ProteinMPNN/esm_emb/${DATASET}_fastas/valid.fa"
)

OUTPUT_BASES=(
  "PIF/ProteinMPNN/${DATASET}_Inference/Base_02/Test_Score_Inference"
  "PIF/ProteinMPNN/${DATASET}_Inference/Base_02/Train_Score_Inference"
  "PIF/ProteinMPNN/${DATASET}_Inference/Base_02/Valid_Score_Inference"
)

for i in "${!FASTA_FILES[@]}"; do
    FASTA_PATH="${FASTA_FILES[$i]}"
    OUT_DIR="${OUTPUT_BASES[$i]}"

    mkdir -p "$OUT_DIR"

    echo "========================================"
    echo "FASTA file: $FASTA_PATH"
    echo "Output dir: $OUT_DIR"
    echo "========================================"

    python PIF/ProteinMPNN/Finetune_codes/FiLM_proteinMPNN_run_classify.py \
        --path_to_model_weights "$MODEL_WEIGHTS" \
        --model_name "$MODEL_NAME" \
        --pdb_path "$PDB_PATH" \
        --pdb_path_chains "$CHAINS_TO_DESIGN" \
        --path_to_fasta "$FASTA_PATH" \
        --out_folder "$OUT_DIR" \
        --score_only 1 \
        --num_seq_per_target 5 \
        --sampling_temp "0.1" \
        --seed 37 \
        --batch_size 1 \
        --use_esm_film \
        --esm_dim "$ESM_DIM" \
        --esm_index_csv "$ESM_INDEX_CSV" \
        --esm_film_type "$ESM_FILM_TYPE" \
        --wt_fasta "$WT_FASTA"

done

echo "Finished scoring all FASTA files."