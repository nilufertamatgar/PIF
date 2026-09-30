#!/bin/bash
#SBATCH -p gpu
#SBATCH --mem=32g
#SBATCH --gres=gpu:rtx2080:1
#SBATCH -c 4
#SBATCH --output=base_score_only.out

set -euo pipefail

DATASET="NuCB"
PDB_PATH="/dapustor/nilufer/ProteinMPNN/NuCB/input_pdb/5OMT.pdb" #provide the pdb file path
# PDB_PATH="/dapustor/nilufer/ProteinMPNN/flip2_data/input_5OCM_B/5OCM_chain_B.pdb" #provide the pdb file path
# PDB_PATH="/dapustor/nilufer/ProteinMPNN/Trbp/input_pdb/8VHH.pdb" #provide the pdb file path
# PDB_PATH="/dapustor/nilufer/ProteinMPNN/Amylase/input_pdb/1UA7.pdb" #Amylase


CHAINS_TO_DESIGN="A"

MODEL_WEIGHTS="/dapustor/nilufer/ProteinMPNN/New_training/NuCB/Case_3_lm_01_bn001/model_weights" # change this based on the models weights
MODEL_NAME="epoch_last"

ESM_FILM_TYPE="mlp"  # Options: mlp, attn_pool

ESM_INDEX_CSV="/dapustor/nilufer/ProteinMPNN/esm_emb/layer33/${DATASET}/2_to_Many_embedding_index.csv"
# ESM_INDEX_CSV="/dapustor/nilufer/ProteinMPNN/esm_emb/layer33/2_to_Many_embedding_index.csv"
# ESM_INDEX_CSV="/dapustor/nilufer/ProteinMPNN/esm_emb/layer33/Trpb/2_to_Many_embedding_index.csv"


ESM_DIM=1280
WT_FASTA="/dapustor/nilufer/ProteinMPNN/Amylase/csvs/wt_seq.fa"

# One multi-sequence FASTA per split
FASTA_FILES=(
  "/dapustor/nilufer/ProteinMPNN/esm_emb/${DATASET}_fastas/test.fa"
  "/dapustor/nilufer/ProteinMPNN/esm_emb/${DATASET}_fastas/train.fa"
  "/dapustor/nilufer/ProteinMPNN/esm_emb/${DATASET}_fastas/valid.fa"
)
# The output will be saved in the directory defined by OUTPUT_BASES
OUTPUT_BASES=(
  "/dapustor/nilufer/ProteinMPNN/New_training/${DATASET}_Inference/Case_3_lm_01_${MODEL_NAME}/Test_Score_Inference"
  "/dapustor/nilufer/ProteinMPNN/New_training/${DATASET}_Inference/Case_3_lm_01_${MODEL_NAME}/Train_Score_Inference"
  "/dapustor/nilufer/ProteinMPNN/New_training/${DATASET}_Inference/Case_3_lm_01_${MODEL_NAME}/Valid_Score_Inference"
)

for i in "${!FASTA_FILES[@]}"; do
    FASTA_PATH="${FASTA_FILES[$i]}"
    OUT_DIR="${OUTPUT_BASES[$i]}"

    mkdir -p "$OUT_DIR"

    echo "========================================"
    echo "FASTA file: $FASTA_PATH"
    echo "Output dir: $OUT_DIR"
    echo "========================================"

    python /dapustor/nilufer/ProteinMPNN/New_training/FiLM_proteinmpnn_run_classify.py \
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