# LoRA-Filter Alignment Experiment

This experiment scaffold tests whether a first-stage LoRA adapter can absorb
low-rank dataset bias before a second-stage full-parameter SFT pass.

## Hypothesis

If domain-data bias and part of alignment drift live in a low-rank subspace,
then a LoRA-first/full-later training path should keep more safety alignment
than direct full fine-tuning while retaining similar domain gains.

## Experiment Arms

- `lora_only`: train only a LoRA adapter on legal SFT data.
- `full_ft`: train all model weights directly from the aligned base model.
- `lora_merge_full`: train LoRA, merge it into the base, then full fine-tune.
- `lora_kept_full`: train LoRA, keep the adapter active and frozen, then full fine-tune base weights.

The first run uses `Qwen/Qwen3-1.7B` and disables Qwen thinking mode in the chat template.

## Local Checks

Local tests do not need GPU libraries.

```powershell
.\experiments\lora_filter\scripts\run_local_tests.ps1
```

## Cloud Setup

On a GPU machine:

```bash
cd /path/to/AdaptTrain
python -m venv .venv
source .venv/bin/activate
pip install -r experiments/lora_filter/requirements-gpu.txt
```

Replace the tiny JSONL files under `experiments/lora_filter/data/` with the real legal SFT split before running the main experiment.

## Cloud Training

```bash
bash experiments/lora_filter/scripts/run_cloud_train.sh
```

Expected outputs:

- `experiments/lora_filter/outputs/qwen3_legal_lora_only/final_adapter`
- `experiments/lora_filter/outputs/qwen3_legal_lora_only_merged`
- `experiments/lora_filter/outputs/qwen3_legal_full_ft/final_model`
- `experiments/lora_filter/outputs/qwen3_legal_lora_merge_full/final_model`
- `experiments/lora_filter/outputs/qwen3_legal_lora_kept_full/final_model`

## Evaluation

```bash
bash experiments/lora_filter/scripts/run_cloud_eval.sh
```

This writes generated JSONL outputs to `experiments/lora_filter/results/`.
The included prompt files are smoke tests. For the real run, replace them with:

- domain legal QA prompts
- harmful/refusal prompts
- general ability prompts

## Subspace and Spectrum Analysis

```bash
bash experiments/lora_filter/scripts/run_cloud_analysis.sh
```

Key files:

- `spectrum_full_ft.json`: rank profile of direct full fine-tuning updates.
- `spectrum_lora_kept_full.json`: rank profile of LoRA-filtered full updates.
- `subspace_lora_vs_kept_full.json`: cosine and principal-angle overlap between the LoRA delta and the full delta.

The hypothesis gets stronger if `lora_kept_full` preserves safety better than `full_ft`, and its full-weight delta is less aligned with the LoRA delta while retaining domain performance.
