#!/usr/bin/env bash
set -euo pipefail

SCRIPT="/home/proif/nilufer/ESM_IF/finetune_code/Nucb_classify.py"

DEVICE="cuda:0"
EPOCHS=50

LOSS_NAME="mask_sppo"
BETA="0.2"
ALPHA="0.2"
LOSS_AVG=false

SPPO_BATCH_SIZE=15
CE_BATCH_SIZE=1
COORD_NOISE_STD="0.01"

ON_THE_FLY_PAIRS=6
RANDOM_REAL_PAIRS=3
POSITIVE_THRESHOLD=2


USE_ESM_FILM=true
ESM_INDEX_CSV="/home/proif/nilufer/ProteinMPNN/esm_emb_63/layer33/NuCB/2_to_Many_embedding_index.csv"
FILM_GATE_LR="5e-3"

DISABLE_DROPOUT=false
LR="1e-6"
REF_MODE="model"

SAMPLE_SEQ="5nai_A 2or8_A 4ihs_A 6hto_B 3cyg_A"

SAVE_EVERY=1
SAVE_BEST=true
RESUME=""

CKPT_BASE_DIR="/home/proif/nilufer/ESM_IF/Models/NuCB"
LOG_BASE_DIR="/home/proif/nilufer/ESM_IF/logs/NuCB"

LAMBDA_CLS=0.5
EXP="Case_1_lm_05"


ts="$(date +"%Y%m%d_%H%M%S")"
CKPT_DIR="${CKPT_BASE_DIR}/train_${EXP}_${ts}"
LOG_FILE="${LOG_BASE_DIR}/train_${EXP}_${ts}.log"

mkdir -p "$LOG_BASE_DIR" "$CKPT_DIR"

SPPO_CSV="/home/proif/nilufer/ProteinMPNN/NuCB/csvs/base_two_to_many.csv"
# SPPO_CSV="/home/proif/soobin/flip2_dataset/trial.csv"
REAL_NEGATIVE_CSV="/home/proif/nilufer/ProteinMPNN/NuCB/csvs/two_to_many_act_seq_most_common_inactive_mut_pos_category_2.csv"

CE_TRAIN_PDB_PATH="/home/proif/soobin/flip2_dataset/train_pdbs"
CE_TRAIN_CSV="/home/proif/soobin/data/final_dataset/train_dataset_final.csv"

TRAIN_REF_PATH="/home/proif/soobin/data/processed_large/ref_precompute"
VALID_REF_PATH="/home/proif/soobin/data/processed_large/ref_precompute"

SPPO_PDB_PATH="/home/proif/nilufer/ProteinMPNN/NuCB/input_pdb/5OMT.pdb"
SPPO_CHAIN_ID="A"

USE_ESM_FILM_FLAG=""
if [[ "$USE_ESM_FILM" == "true" ]]; then
  USE_ESM_FILM_FLAG="--use_esm_film"
fi

LOSS_AVG_FLAG=""
if [[ "$LOSS_AVG" == "true" ]]; then
  LOSS_AVG_FLAG="--loss_avg"
fi

DISABLE_DROPOUT_FLAG=""
if [[ "$DISABLE_DROPOUT" == "true" ]]; then
  DISABLE_DROPOUT_FLAG="--disable_dropout"
fi

SAVE_BEST_FLAG=""
if [[ "$SAVE_BEST" == "true" ]]; then
  SAVE_BEST_FLAG="--save_best"
fi

RESUME_FLAG=""
if [[ -n "$RESUME" ]]; then
  RESUME_FLAG="--resume $RESUME"
fi

CMD=(
  python "$SCRIPT"

  --epochs "$EPOCHS"
  --device "$DEVICE"

  ${USE_ESM_FILM_FLAG}
  --esm_index_csv "$ESM_INDEX_CSV"
  --sppo_csv "$SPPO_CSV"
  --sppo_batch_size "$SPPO_BATCH_SIZE"
  --pair_threshold 0.1
  --on_the_fly_pairs "$ON_THE_FLY_PAIRS"

  --real_negative_csv "$REAL_NEGATIVE_CSV"
  --random_real_pairs "$RANDOM_REAL_PAIRS"
  --positive_threshold "$POSITIVE_THRESHOLD"

  --ce_train_pdb_paths "$CE_TRAIN_PDB_PATH"
  --ce_train_csv "$CE_TRAIN_CSV"
  --ce_batch_size "$CE_BATCH_SIZE"

  --loss_name "$LOSS_NAME"
  --beta "$BETA"
  --alpha "$ALPHA"
  ${LOSS_AVG_FLAG}
  ${DISABLE_DROPOUT_FLAG}

  --lr "$LR"
  --film_gate_lr "$FILM_GATE_LR"
  --ref_mode "$REF_MODE"

  --train_ref_path "$TRAIN_REF_PATH"
  --valid_ref_path "$VALID_REF_PATH"

  --save_dir "$CKPT_DIR"
  --save_every "$SAVE_EVERY"
  ${SAVE_BEST_FLAG}

  --log_file "$LOG_FILE"
  --sample_seq $SAMPLE_SEQ

  --sppo_pdb_path "$SPPO_PDB_PATH"
  --sppo_chain_id "$SPPO_CHAIN_ID"
  --coord_noise_std "$COORD_NOISE_STD"
  --lambda_cls "$LAMBDA_CLS"

  ${RESUME_FLAG}
)

start_time=$(date +%s)

{
  echo "========== ESM-IF Training =========="
  echo "Start time : $(date -Iseconds)"
  echo "Host       : $(hostname || echo unknown)"
  echo "Device     : $DEVICE"
  echo "Run name   : $ts"
  echo "Experiment : $EXP"
  echo "Loss       : $LOSS_NAME (beta=$BETA, alpha=$ALPHA) avg=$LOSS_AVG"
  echo "SPPO CSV   : $SPPO_CSV"
  echo "Recomb Neg : $REAL_NEGATIVE_CSV"
  echo "SPPO pairs : target_gap=$ON_THE_FLY_PAIRS recombinant=$RANDOM_REAL_PAIRS"
  echo "CE batch   : $CE_BATCH_SIZE"
  echo "Epoch      : $EPOCHS"
  echo "Checkpoints: $CKPT_DIR"
  echo "Log file   : $LOG_FILE"
  echo "Command    : ${CMD[*]}"
  echo "======================================"
} | tee "$LOG_FILE"

PYTHONUNBUFFERED=1 "${CMD[@]}"

end_time=$(date +%s)
elapsed=$((end_time - start_time))

hours=$((elapsed / 3600))
mins=$(((elapsed % 3600) / 60))
secs=$((elapsed % 60))

{
  echo "End time   : $(date -Iseconds)"
  echo "Elapsed    : ${hours}h ${mins}m ${secs}s"
  echo "Done. Logs at: $LOG_FILE"
  echo "--------------------------------------"
} | tee -a "$LOG_FILE"