#!/bin/bash
#SBATCH -p gpu
#SBATCH --mem=32g
#SBATCH --gres=gpu:rtx2080:1
#SBATCH -c 2
#SBATCH --output=example_1.out

source activate mlfold
MODE="Multi"
MODEL="PIF"
MODEL_WEIGHTS="/PIF/Amylase/2_to_Many_PIF_check_bn001/model_weights"
MODEL_NAME="best"

folder_with_pdbs="/PIF/ProteinMPNN/Sampled_Sequences/Pretrained/${MODE}_Chain"

output_dir="/ProteinMPNN/Sampled_Sequences/${MODEL}/${MODE}"

if [ ! -d $output_dir ]
then
    mkdir -p $output_dir
fi

path_for_parsed_chains=$output_dir"/parsed_pdbs.jsonl"

python /PIF/ProteinMPNN/Finetune_codes/parse_multiple_chains.py --input_path=$folder_with_pdbs --output_path=$path_for_parsed_chains

python /PIF/ProteinMPNN/Finetune_codes/FiLM_proteinMPNN_run.py \
        --path_to_model_weights "$MODEL_WEIGHTS" \
        --model_name "$MODEL_NAME" \
        --jsonl_path $path_for_parsed_chains \
        --out_folder $output_dir \
        --num_seq_per_target 1 \
        --sampling_temp "0.1" \
        --seed 37 \
        --batch_size 1 
        