# LoRA-Filter Experiment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local-testable, cloud-runnable experiment scaffold for testing LoRA-first/full-later alignment preservation.

**Architecture:** The code lives under `experiments/lora_filter` as a small Python package. Local tests use only the standard library; GPU-only dependencies are imported lazily by training, generation, and analysis entrypoints.

**Tech Stack:** Python 3.10, `unittest` locally, and `torch`, `transformers`, `datasets`, `peft`, `accelerate` on GPU machines.

---

### Task 1: Local Core Utilities

**Files:**
- Create: `experiments/lora_filter/src/lora_filter/config.py`
- Create: `experiments/lora_filter/src/lora_filter/data.py`
- Create: `experiments/lora_filter/src/lora_filter/matrix.py`
- Test: `experiments/lora_filter/tests/test_config.py`
- Test: `experiments/lora_filter/tests/test_data.py`
- Test: `experiments/lora_filter/tests/test_matrix.py`

- [x] **Step 1: Write failing tests for config loading, data coercion, and pure-Python matrix helpers**

- [x] **Step 2: Run tests and confirm missing-module failures**

Run: `$env:PYTHONPATH='experiments/lora_filter/src'; python -m unittest discover -s experiments/lora_filter/tests -v`

- [x] **Step 3: Implement config, data, and matrix helpers**

- [x] **Step 4: Run tests and confirm they pass**

Run: `$env:PYTHONPATH='experiments/lora_filter/src'; python -m unittest discover -s experiments/lora_filter/tests -v`

Expected: all local tests pass.

### Task 2: Cloud Training Entrypoint

**Files:**
- Create: `experiments/lora_filter/src/lora_filter/train_sft.py`
- Create: `experiments/lora_filter/src/lora_filter/merge_lora.py`
- Test: `experiments/lora_filter/tests/test_train_entrypoint.py`
- Test: `experiments/lora_filter/tests/test_analysis_entrypoints.py`

- [x] **Step 1: Write import tests that verify entrypoints do not require GPU dependencies at import time**

- [x] **Step 2: Implement lazy imports and SFT modes**

Supported modes: `lora_only`, `full_ft`, `lora_merge_full`, `lora_kept_full`.

- [x] **Step 3: Verify local imports pass**

Run: `$env:PYTHONPATH='experiments/lora_filter/src'; python -m unittest discover -s experiments/lora_filter/tests -v`

Expected: all local tests pass without `torch`, `transformers`, `datasets`, or `peft`.

### Task 3: Evaluation and Analysis Entrypoints

**Files:**
- Create: `experiments/lora_filter/src/lora_filter/eval_generate.py`
- Create: `experiments/lora_filter/src/lora_filter/analyze_spectrum.py`
- Create: `experiments/lora_filter/src/lora_filter/analyze_subspace.py`

- [x] **Step 1: Add generation script for JSONL prompt files**

- [x] **Step 2: Add singular-spectrum analysis for full-weight deltas**

- [x] **Step 3: Add LoRA/full delta overlap analysis using a merged LoRA checkpoint**

- [x] **Step 4: Verify entrypoints import locally**

Run: `$env:PYTHONPATH='experiments/lora_filter/src'; python -m unittest discover -s experiments/lora_filter/tests -v`

Expected: all local tests pass.

### Task 4: Configs, Scripts, and Docs

**Files:**
- Create: `experiments/lora_filter/configs/*.json`
- Create: `experiments/lora_filter/scripts/*.sh`
- Create: `experiments/lora_filter/scripts/run_local_tests.ps1`
- Create: `experiments/lora_filter/README.md`
- Create: `experiments/lora_filter/requirements-gpu.txt`

- [x] **Step 1: Add four Qwen3 legal experiment configs**

- [x] **Step 2: Add local test script and cloud train/eval/analysis scripts**

- [x] **Step 3: Add README with cloud execution order and output paths**

- [x] **Step 4: Run final local verification**

Run: `$env:PYTHONPATH='experiments/lora_filter/src'; python -m unittest discover -s experiments/lora_filter/tests -v`

Expected: all local tests pass.
