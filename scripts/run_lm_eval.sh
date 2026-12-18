OUTPUT_DIR="output/compare_methods_wikitext_gpt2"

# Use given model_dir is passed from cmd line args
model_dir=${1:-"${OUTPUT_DIR}/seed=0,method=lora,rank=8,lr=2e-3"}

# Create shortcut file to pass for lm_eval with a comma-free name bc it doesn't like commas
model_dir_clean="${OUTPUT_DIR}/_model_for_lm_eval"
rm -f "${model_dir_clean}"
ln -sfn "$(realpath ${model_dir})" "${model_dir_clean}"

if [[ -f "${model_dir_clean}/adapter_config.json" ]]; then
  model_arg="pretrained=gpt2,peft=${model_dir_clean}"
else
  model_arg="pretrained=${model_dir_clean}"
fi

accelerate launch -m lm_eval --model hf \
  --model_args "${model_arg}" \
  --tasks hellaswag,piqa,boolq,arc_challenge,winogrande \
  --batch_size auto \
  --output_path "${model_dir_clean}/lm_eval.json"
