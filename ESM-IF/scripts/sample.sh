#!/usr/bin/env bash
set -euo pipefail

SCRIPT="/home/proif/nilufer/ESM_IF/finetune_code/sample.py"
ts="$(date +"%Y%m%d_%H%M%S")"

# MODEL_ID="20260101_093412" # CHANGE
# EPOCH="best" 

# for running baseline [MODEL_NAME = "Baseline", MODEL_PATH = ""]
MODEL_NAME="Trbp_FiLm_1e-6"  # or "Baseline"
MODEL_PATH="/home/proif/nilufer/ESM_IF/Models/Trbp/train_FiLM_20260825_103113/best.pt" # Or "" for baseline 
# MODEL_NAME="Baseline"
# MODEL_PATH=""
TEMP=0.1
DEVICE="cuda:0"

MODE="Single"
# output directories - out_dir = sampled sequence & log probability | log_dir = logging
OUT_DIR="/home/proif/nilufer/ESM_IF/Sampling/${MODEL_NAME}/${MODE}" # "/home/proif/soobin/results"
LOG_DIR="/home/proif/nilufer/ESM_IF/Sampling/Inference_logs/${MODEL_NAME}/${MODE}" #"/home/proif/soobin/logs/inference/T${TEMP}"
LOG_FILE="${LOG_DIR}/${MODEL_NAME}_T${TEMP}_${ts}.log"
mkdir -p "$LOG_DIR" "$OUT_DIR"

# --partial_seq_path "/home/proif/soobin/data/evaluation/partial_seq" # csv in {pdb_name}_{chain_id} (Optional)

CMD=(
  python "$SCRIPT"
  --pdb_folder_path "/home/proif/nilufer/ESM_IF/Sampling/ESMIF_testset/${MODE}/input_pdb"
  --seed 42
  --temperature "$TEMP"
  --sample_n_seq 1
  --device "$DEVICE"
  --model_path "$MODEL_PATH"
  --model_name "$MODEL_NAME"
  --out_dir "$OUT_DIR"
  --log_file "$LOG_FILE"
  --save_logprob
)

start_time=$(date +%s)

{
  echo "========== ESM-IF Inference =========="
  echo "Start time : $(date -Iseconds)"
  echo "Model path : $MODEL_PATH"
  echo "Model name : $MODEL_NAME"
  echo "Temperature: $TEMP"
  echo "Device     : $DEVICE"
  echo "Log file   : $LOG_FILE"
  echo "Output dir : $OUT_DIR"
  echo "Command    : ${CMD[*]}"
  echo "======================================"
} | tee "$LOG_FILE"

PYTHONUNBUFFERED=1 "${CMD[@]}" 2>&1 | tee -a "$LOG_FILE"

# elapsed time & format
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