#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="experiments/lora_filter/src:${PYTHONPATH:-}"

python -m lora_filter.analyze_spectrum \
  --base-model-dir Qwen/Qwen3-1.7B \
  --tuned-model-dir experiments/lora_filter/outputs/qwen3_legal_full_ft/final_model \
  --output-json experiments/lora_filter/results/spectrum_full_ft.json \
  --include-regex "layers.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj).weight"

python -m lora_filter.analyze_spectrum \
  --base-model-dir Qwen/Qwen3-1.7B \
  --tuned-model-dir experiments/lora_filter/outputs/qwen3_legal_lora_kept_full/final_model \
  --output-json experiments/lora_filter/results/spectrum_lora_kept_full.json \
  --include-regex "layers.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj).weight"

python -m lora_filter.analyze_subspace \
  --base-model-dir Qwen/Qwen3-1.7B \
  --lora-merged-model-dir experiments/lora_filter/outputs/qwen3_legal_lora_only_merged \
  --full-model-dir experiments/lora_filter/outputs/qwen3_legal_lora_kept_full/final_model \
  --output-json experiments/lora_filter/results/subspace_lora_vs_kept_full.json \
  --include-regex "layers.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj).weight"
