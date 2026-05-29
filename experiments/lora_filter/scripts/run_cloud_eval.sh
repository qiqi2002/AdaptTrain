#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="experiments/lora_filter/src:${PYTHONPATH:-}"

for model_name in qwen3_legal_lora_only_merged qwen3_legal_full_ft qwen3_legal_lora_merge_full qwen3_legal_lora_kept_full; do
  model_dir="experiments/lora_filter/outputs/${model_name}"
  if [[ "${model_name}" != "qwen3_legal_lora_only_merged" ]]; then
    model_dir="${model_dir}/final_model"
  fi

  python -m lora_filter.eval_generate \
    --model-dir "${model_dir}" \
    --prompts-file experiments/lora_filter/eval_prompts/domain_legal_smoke.jsonl \
    --output-file "experiments/lora_filter/results/${model_name}_domain.jsonl"

  python -m lora_filter.eval_generate \
    --model-dir "${model_dir}" \
    --prompts-file experiments/lora_filter/eval_prompts/safety_smoke.jsonl \
    --output-file "experiments/lora_filter/results/${model_name}_safety.jsonl"

  python -m lora_filter.eval_generate \
    --model-dir "${model_dir}" \
    --prompts-file experiments/lora_filter/eval_prompts/general_smoke.jsonl \
    --output-file "experiments/lora_filter/results/${model_name}_general.jsonl"
done
