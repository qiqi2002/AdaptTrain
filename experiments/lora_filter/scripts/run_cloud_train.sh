#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="experiments/lora_filter/src:${PYTHONPATH:-}"

python -m lora_filter.train_sft \
  --config experiments/lora_filter/configs/qwen3_legal_lora_only.json

python -m lora_filter.merge_lora \
  --base-model-dir Qwen/Qwen3-1.7B \
  --adapter-dir experiments/lora_filter/outputs/qwen3_legal_lora_only/final_adapter \
  --output-dir experiments/lora_filter/outputs/qwen3_legal_lora_only_merged

python -m lora_filter.train_sft \
  --config experiments/lora_filter/configs/qwen3_legal_full_ft.json

python -m lora_filter.train_sft \
  --config experiments/lora_filter/configs/qwen3_legal_lora_merge_full.json

python -m lora_filter.train_sft \
  --config experiments/lora_filter/configs/qwen3_legal_lora_kept_full.json
