#!/bin/bash
# Runs T5 on SQuAD v2.

# Environment setup
export TOKENIZERS_PARALLELISM=false
# export CUDA_VISIBLE_DEVICES=0

source "scripts/gpu_count.sh"
RUNNER=(torchrun --standalone --nproc_per_node "$(gpu_count)")

# Experiment configuration
model=t5
task=squadv2
optim=adamw  # sgd or adamw
lora=lora  # lora, lora_one, lora_pro, psilora, psilora_async, psilora_proj, psilora_fista, scaled_psilora, scaled_psilora_async, precond_lora, svdlora, svdlora_fista, or full
num_train_epochs=2

# Optim

lr=1e-4  # SGD (~5e-3), AdamW (~1e-5)
momentum=0.9
adam_beta1=0.9
adam_beta2=0.999
adam_epsilon=1e-8
weight_decay=0.0
max_grad_norm=1.0

# LoRA
lora_rank=8
lora_one_init_batch_size=1
lora_one_init_iters=8
lora_one_gamma=128
# PSI-LoRA params
psilora_iters=0
psilora_prox_reg=1e-2
# Scaled PSI-LoRA params
# lr=0.05
psilora_damping=1e-5
psilora_beta1=0.9
psilora_beta2=0.9
psilora_kfac_metric=true
psilora_metric_power=0.5
lr_for_non_lora=1e-3

# SVDLoRA + AdamW
# optim=adamw
# lora=svdlora
# lr=1e-4

# PrecondLoRA + SGD
# optim=sgd
# lora=precond_lora
# lr=5.0001e-3

# Default command
cmd=(
  "${RUNNER[@]}" src/run_seq2seq_qa.py \
    --model_name_or_path google-t5/t5-small \
    --dataset_name squad_v2 \
    --target_modules "q,v" \
    --context_column context \
    --question_column question \
    --answer_column answers \
    --do_train \
    --do_eval \
    --lr_scheduler_type "linear" \
    --evaluation_strategy steps \
    --save_strategy steps \
    --eval_steps 2000 \
    --save_steps 4000 \
    --logging_steps 50 \
    --per_device_train_batch_size 12 \
    --max_seq_length 384 \
    --doc_stride 128 \
    --num_train_epochs $num_train_epochs \
    --warmup_ratio 0.03 \
    --bf16 \
    --report_to tensorboard \
    --version_2_with_negative \
    --predict_with_generate \
    --generation_max_length 16 \
    --generation_num_beams 1 \
    --load_best_model_at_end \
    --metric_for_best_model eval_f1 \
    --greater_is_better True \
    --save_total_limit 1
)


# ================ OPTIM ================
if [[ $optim == "sgd" ]]; then
  cmd+=(
    --optim sgd \
    --learning_rate $lr \
    --momentum $momentum \
    --weight_decay $weight_decay \
    --max_grad_norm $max_grad_norm
  )
  optim_id="sgd(lr=${lr}_momentum=${momentum}_wd=${weight_decay}_clip=${max_grad_norm})"

elif [[ $optim == "adamw" ]]; then
  cmd+=(
    --optim adamw_torch \
    --learning_rate $lr \
    --adam_beta1 $adam_beta1 \
    --adam_beta2 $adam_beta2 \
    --adam_epsilon $adam_epsilon \
    --weight_decay $weight_decay \
    --max_grad_norm $max_grad_norm
  )
  optim_id="adamw(lr=${lr}_betas=${adam_beta1},${adam_beta2}_eps=${adam_epsilon}_wd=${weight_decay}_clip=${max_grad_norm})"
fi

# ================ LORA ================
if [[ $lora == "lora" ]]; then
  cmd+=(
    --adapter_method lora \
    --adapter_optimizer default \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank
  )
  lora_id="lora(rank=${lora_rank})"

elif [[ $lora == "lora_one" ]]; then
  cmd+=(
    --adapter_method lora \
    --adapter_optimizer lora_one \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank \
    --lora_one_init_batch_size $lora_one_init_batch_size \
    --lora_one_init_iters $lora_one_init_iters \
    --lora_one_gamma $lora_one_gamma
  )
  lora_id="lora_one(rank=${lora_rank}_bsz=${lora_one_init_batch_size}_iters=${lora_one_init_iters}_gamma=${lora_one_gamma})"

elif [[ $lora == "lora_pro" ]]; then
  cmd+=(
    --adapter_method lora \
    --adapter_optimizer lora_pro \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank
  )
  lora_id="lora_pro(rank=${lora_rank})"

elif [[ $lora == "svdlora" ]]; then
  cmd+=(
    --adapter_method svdlora \
    --adapter_optimizer default \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank
  )
  lora_id="svdlora(rank=${lora_rank})"

elif [[ $lora == "svdlora_fista" ]]; then
  cmd+=(
    --adapter_method svdlora \
    --adapter_optimizer svdlora_fista \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank
  )
  lora_id="svdlora_fista(rank=${lora_rank})"

elif [[ $lora == "psilora" ]]; then
  cmd+=(
    --adapter_method lora \
    --adapter_optimizer psilora \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank \
    --psilora_lookahead_iters $psilora_iters \
    --psilora_prox_reg $psilora_prox_reg
  )
  lora_id="psilora(rank=${lora_rank}_iters=${psilora_iters}_proxreg=${psilora_prox_reg})"

elif [[ $lora == "psilora_async" ]]; then
  cmd+=(
    --adapter_method lora \
    --adapter_optimizer psilora_async \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank \
    --psilora_lookahead_iters $psilora_iters \
    --psilora_prox_reg $psilora_prox_reg
  )
  lora_id="psilora_async(rank=${lora_rank}_iters=${psilora_iters}_proxreg=${psilora_prox_reg})"

elif [[ $lora == "psilora_proj" ]]; then
  cmd+=(
    --adapter_method lora \
    --adapter_optimizer psilora_proj \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank \
    --psilora_lookahead_iters $psilora_iters \
    --psilora_prox_reg $psilora_prox_reg
  )
  lora_id="psilora_proj(rank=${lora_rank}_iters=${psilora_iters}_proxreg=${psilora_prox_reg})"

elif [[ $lora == "psilora_fista" ]]; then
  cmd+=(
    --adapter_method lora \
    --adapter_optimizer psilora_fista \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank \
    --psilora_lookahead_iters $psilora_iters \
    --psilora_prox_reg $psilora_prox_reg
  )
  lora_id="psilora_fista(rank=${lora_rank}_iters=${psilora_iters}_proxreg=${psilora_prox_reg})"

elif [[ $lora == "scaled_psilora" ]]; then
  cmd+=(
    --adapter_method lora \
    --adapter_optimizer scaled_psilora \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank \
    --psilora_lookahead_iters $psilora_iters \
    --psilora_prox_reg $psilora_prox_reg \
    --psilora_damping $psilora_damping \
    --psilora_beta1 $psilora_beta1 \
    --psilora_beta2 $psilora_beta2 \
    --psilora_metric_power $psilora_metric_power \
    --learning_rate_for_non_lora $lr_for_non_lora
  )
  if [[ $psilora_kfac_metric == "true" ]]; then
    cmd+=(--psilora_kfac_metric)
  fi
  lora_id="scaled_psilora(rank=${lora_rank}_iters=${psilora_iters}_proxreg=${psilora_prox_reg}_damping=${psilora_damping}_beta1=${psilora_beta1}_beta2=${psilora_beta2}_metricpow=${psilora_metric_power}_kfac=${psilora_kfac_metric}_lr_non_lora=${lr_for_non_lora})"

elif [[ $lora == "scaled_psilora_async" ]]; then
  cmd+=(
    --adapter_method lora \
    --adapter_optimizer scaled_psilora_async \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank \
    --psilora_lookahead_iters $psilora_iters \
    --psilora_prox_reg $psilora_prox_reg \
    --psilora_damping $psilora_damping \
    --psilora_beta1 $psilora_beta1 \
    --psilora_beta2 $psilora_beta2 \
    --psilora_metric_power $psilora_metric_power \
    --learning_rate_for_non_lora $lr_for_non_lora
  )
  if [[ $psilora_kfac_metric == "true" ]]; then
    cmd+=(--psilora_kfac_metric)
  fi
  lora_id="scaled_psilora_async(rank=${lora_rank}_iters=${psilora_iters}_proxreg=${psilora_prox_reg}_damping=${psilora_damping}_beta1=${psilora_beta1}_beta2=${psilora_beta2}_metricpow=${psilora_metric_power}_kfac=${psilora_kfac_metric}_lr_non_lora=${lr_for_non_lora})"

elif [[ $lora == "precond_lora" ]]; then
  cmd+=(
    --adapter_method lora \
    --adapter_optimizer precond_lora \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank \
    --psilora_prox_reg $psilora_prox_reg
  )
  lora_id="precond_lora(rank=${lora_rank}_proxreg=${psilora_prox_reg})"

elif [[ $lora == "full" ]]; then
  cmd+=(
    --adapter_method full \
    --adapter_optimizer default
  )
  lora_id=full

else
  echo "Unknown LoRA method: $lora"
  exit 1
fi

# Create output dir and add output dir args
exp_name="${model}_${task}_${optim}_${lora}"
method_id="${optim_id}_${lora_id}"
output_dir="output/${exp_name}/${method_id}"
cmd+=(--output_dir "${output_dir}" --logging_dir "${output_dir}/logs/")

# Quick skip if results already exist
if [[ -s "${output_dir}/all_results.json" ]]; then
  echo "Run already completed. Skipping: ${output_dir}"
  exit 0
fi

# Execute command
echo ""
echo "Running: $output_dir"
echo "+ ${cmd[@]}"
"${cmd[@]}"
