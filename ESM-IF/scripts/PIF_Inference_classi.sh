#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# MODEL
# ============================================================
DATASET="NuCB"
MODEL_NAME="Case_2_lm_1_last"
NUM_CLASSES=4
MODEL_PATH="/home/proif/nilufer/ESM_IF/Models/NuCB/train_Case_2_lm_1_20260916_191612/checkpoint_epoch_049.pt"

# Baseline example
# MODEL_NAME="Baseline"
# MODEL_PATH=""

# ============================================================
# SETTINGS
# ============================================================

DEVICE="cuda:0"

BASE_DIR="/home/proif/nilufer/ESM_IF/${DATASET}"
FASTA_DIR="${BASE_DIR}/fasta_files"

SCRIPT="/home/proif/nilufer/ESM_IF/finetune_code/Inference_classi.py"

TARGET="${DATASET}"
MODE="singlechain"
# ---------------- FiLM ----------------
# Set USE_ESM_FILM=1 for FiLM-trained checkpoints, 0 for plain ESM-IF.
USE_ESM_FILM=1
ESM_INDEX_CSV="/home/proif/nilufer/ProteinMPNN/esm_emb_63/layer33/${DATASET}/2_to_Many_embedding_index.csv"
ESM_DIM=1280
ESM_FILM_TYPE="mlp"

if [[ "$USE_ESM_FILM" == "1" ]]; then
    MODE="singlechain"
else
    MODE="${MODE}"
fi

# PDB_FILE="/home/proif/nilufer/ProteinMPNN/IRED/input_5OCM_B/5OCM_chain_B.pdb" #IRED
# PDB_FILE="/home/proif/nilufer/ProteinMPNN/Amylase/input_pdb/1UA7.pdb"  #Amylase
PDB_FILE="/home/proif/nilufer/ProteinMPNN/NuCB/input_pdb/5OMT.pdb"  #NuCB
# PDB_FILE="/home/proif/nilufer/ProteinMPNN/Trbp/input_pdb/8VHH.pdb"  #Trbp

ts=$(date +"%Y%m%d_%H%M%S")

# ============================================================
# RUNS
# ============================================================
# Split    Chain
RUNS=(
    "test A"
    # "valid A"
    "train A"
)

for RUN in "${RUNS[@]}"; do

    read -r SPLIT CHAIN <<< "$RUN"

    SEQ_FILE="${FASTA_DIR}/${SPLIT}.fa"

    OUT_DIR="${BASE_DIR}/${MODEL_NAME}/${SPLIT}/chain_${CHAIN}"
    LOG_DIR="${BASE_DIR}/logging/${MODEL_NAME}/${SPLIT}"

    mkdir -p "$OUT_DIR"
    mkdir -p "$LOG_DIR"

    LOG_FILE="${LOG_DIR}/${TARGET}_chain${CHAIN}_${ts}.log"

    if [[ ! -f "$PDB_FILE" ]]; then
        echo "[ERROR] Missing PDB: $PDB_FILE"
        exit 1
    fi

    if [[ ! -f "$SEQ_FILE" ]]; then
        echo "[ERROR] Missing FASTA: $SEQ_FILE"
        exit 1
    fi

    N_SEQS=$(grep -c '^>' "$SEQ_FILE" || true)

    CMD=(
        python "$SCRIPT"
        --mode "$MODE"
        --seed 42
        --device "$DEVICE"
        --model_path "$MODEL_PATH"
        --model_name "$MODEL_NAME"
        --out_dir "$OUT_DIR"
        --log_file "$LOG_FILE"
        --pdbfile "$PDB_FILE"
        --chain "$CHAIN"
        --seqfile "$SEQ_FILE"
        --num_classes "$NUM_CLASSES"
    )

    if [[ "$USE_ESM_FILM" == "1" ]]; then
        if [[ ! -f "$ESM_INDEX_CSV" ]]; then
            echo "[ERROR] Missing ESM index: $ESM_INDEX_CSV"
            exit 1
        fi
        CMD+=(
            --use_esm_film
            --esm_index_csv "$ESM_INDEX_CSV"
            --esm_dim "$ESM_DIM"
            --esm_film_type "$ESM_FILM_TYPE"
        )
    fi

    start_time=$(date +%s)

    {
        echo "=================================================="
        echo "Start time : $(date -Iseconds)"
        echo "Split      : $SPLIT  (${N_SEQS} sequences)"
        echo "Chain      : $CHAIN"
        echo "Target     : $TARGET"
        echo "Model      : $MODEL_NAME"
        echo "Mode       : $MODE"
        echo "FiLM       : $USE_ESM_FILM"
        echo "ESM index  : ${ESM_INDEX_CSV:-none}"
        echo "Device     : $DEVICE"
        echo "PDB        : $PDB_FILE"
        echo "FASTA      : $SEQ_FILE"
        echo "Output     : $OUT_DIR"
        echo "Log        : $LOG_FILE"
        echo "Command    : ${CMD[*]}"
        echo "=================================================="
    } | tee "$LOG_FILE"

    PYTHONUNBUFFERED=1 "${CMD[@]}" 2>&1 | tee -a "$LOG_FILE"

    end_time=$(date +%s)
    elapsed=$((end_time - start_time))

    {
        echo ""
        echo "Finished : $(date -Iseconds)"
        echo "Elapsed  : $((elapsed/3600))h $(((elapsed%3600)/60))m $((elapsed%60))s"
        echo "=================================================="
        echo ""
    } | tee -a "$LOG_FILE"

done