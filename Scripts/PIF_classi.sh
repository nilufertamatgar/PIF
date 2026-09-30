#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN=python
SCRIPT="/dapustor/nilufer/ProteinMPNN/New_training/Nucb_classification.py"

BASE_OUT_DIR="/dapustor/nilufer/ProteinMPNN/New_training/NuCB/2_to_Many"

CSV_PATH_TRAIN="/dapustor/nilufer/ProteinMPNN/NuCB/csvs/base_two_to_many.csv"

POSITIVE_POOL_CSV="/dapustor/nilufer/ProteinMPNN/NuCB/csvs/base_two_to_many.csv"
REAL_NEGATIVE_CSV="/dapustor/nilufer/ProteinMPNN/NuCB/csvs/two_to_many_act_seq_most_common_inactive_mut_pos_category_2.csv"

# ---------- ESM ----------
ESM_INDEX_CSV="/dapustor/nilufer/ProteinMPNN/esm_emb/layer33/NuCB/2_to_Many_embedding_index.csv"
ESM_DIM=1280
# -------------------------

USE_ACTIVITY_WEIGHTING=0
RELEVANCE_TAU=1
RELEVANCE_ALPHA=2.0
# ---------------------------------------------------
LOSS_NAME="mask_sppo"
POSITIVE_THRESHOLD=2
REAL_PAIRS_PER_STEP=3

LAMBDA_CLS=0.1
NUM_CLASSES=4

EXP_NAME="CPO_cls_loss_4"
GATE_LR=5e-3
ESM_FiLM_TYPE="mlp"

BACKBONE_NOISES=(
  "0.01"
)

for bn in "${BACKBONE_NOISES[@]}"; do

  if [[ "$bn" == "0.01" ]]; then
    BN_TAG="bn001"
  else
    BN_TAG="bn000"
  fi

  # Tag the run so weighted and unweighted outputs never collide
  if [[ "$USE_ACTIVITY_WEIGHTING" == "1" ]]; then
    W_TAG="_wtau${RELEVANCE_TAU}a${RELEVANCE_ALPHA}"
  else
    W_TAG=""
  fi

  REAL_PAIR_NAME="${EXP_NAME}_${BN_TAG}${W_TAG}"

  OUT_DIR="${BASE_OUT_DIR}_${REAL_PAIR_NAME}"
  LOG_DIR="${OUT_DIR}/run_logs"
  mkdir -p "$LOG_DIR"

  RUN_TAG="$(date +%Y%m%d_%H%M%S)"
  LOG_FILE="${LOG_DIR}/proteinmpnn_flip2_${REAL_PAIR_NAME}_${RUN_TAG}.log"

  CMD=(
    "$PYTHON_BIN" "$SCRIPT"
    --path_for_outputs "$OUT_DIR"
    --csv_path_train "$CSV_PATH_TRAIN"
    --train_pos_seq_coord_path /dapustor/nilufer/ProteinMPNN/NuCB/structure
    --flip2_pdb_id 5OMT_A
    --ce_csv_path_train /dapustor/nilufer/YYH/ProteinMPNN/data/train_protein_mpnn_final.csv \
    --ce_pos_seq_coord_path /dapustor/nilufer/YYH/ProteinMPNN/data/train_pos_seq_coords_with_mask \
    --num_epochs 50
    --flip2_minibatch_size 15
    --max_pairs_per_step 12
    --ce_batch_size 1
    --pair_threshold 0.1
    --beta 0.2
    --lambda_ce 0.2
    --backbone_noise "$bn"
    --flip2_backbone_noise 0
    --save_model_every_n_epochs 1
    --onthefly_pairs_per_step 12
    --real_pairs_per_step "$REAL_PAIRS_PER_STEP"
    --positive_pool_csv "$POSITIVE_POOL_CSV"
    --real_negative_csv "$REAL_NEGATIVE_CSV"
    --positive_threshold "$POSITIVE_THRESHOLD"
    --use_esm_film
    --esm_dim "$ESM_DIM"
    --esm_index_csv "$ESM_INDEX_CSV"
    --esm_film_type "$ESM_FiLM_TYPE"
    --gate_lr "$GATE_LR"
    --loss_name "$LOSS_NAME"
    --lambda_cls "$LAMBDA_CLS"
    --num_classes "$NUM_CLASSES"

  )

  if [[ "$USE_ACTIVITY_WEIGHTING" == "1" ]]; then
    CMD+=(
      --use_activity_weighting
      --relevance_tau "$RELEVANCE_TAU"
      --relevance_alpha "$RELEVANCE_ALPHA"
    )
  fi

  echo "=========================================="
  echo "Running experiment: ${REAL_PAIR_NAME}"
  echo "Backbone noise    : ${bn}"
  echo "Positive pool CSV : ${POSITIVE_POOL_CSV}"
  echo "Real negative CSV : ${REAL_NEGATIVE_CSV}"
  echo "ESM index         : ${ESM_INDEX_CSV}"
  echo "ESM dimension     : ${ESM_DIM}"
  echo "Activity weighting: ${USE_ACTIVITY_WEIGHTING} (tau=${RELEVANCE_TAU}, alpha=${RELEVANCE_ALPHA})"
  echo "Output dir        : ${OUT_DIR}"
  echo "Log file          : ${LOG_FILE}"
  echo "=========================================="

  "${CMD[@]}" 2>&1 | tee "$LOG_FILE"

done
