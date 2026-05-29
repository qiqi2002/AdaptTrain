from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    result = analyze_subspace(
        base_model_dir=args.base_model_dir,
        lora_merged_model_dir=args.lora_merged_model_dir,
        full_model_dir=args.full_model_dir,
        output_json=args.output_json,
        include_regex=args.include_regex,
        subspace_rank=args.subspace_rank,
    )
    print(json.dumps(result["summary"], indent=2))
    return 0


def analyze_subspace(
    base_model_dir: str,
    lora_merged_model_dir: str,
    full_model_dir: str,
    output_json: str,
    include_regex: Optional[str] = None,
    subspace_rank: int = 8,
) -> Dict[str, Any]:
    torch, AutoModelForCausalLM = _import_model_stack()
    pattern = re.compile(include_regex) if include_regex else None
    base = _load_state_dict(base_model_dir, AutoModelForCausalLM, torch)
    lora_merged = _load_state_dict(lora_merged_model_dir, AutoModelForCausalLM, torch)
    full = _load_state_dict(full_model_dir, AutoModelForCausalLM, torch)

    dot_total = 0.0
    lora_norm_sq = 0.0
    full_norm_sq = 0.0
    records = []
    for name, base_tensor in base.items():
        if pattern and not pattern.search(name):
            continue
        lora_tensor = lora_merged.get(name)
        full_tensor = full.get(name)
        if lora_tensor is None or full_tensor is None:
            continue
        if base_tensor.shape != lora_tensor.shape or base_tensor.shape != full_tensor.shape:
            continue
        if base_tensor.ndim < 2 or not torch.is_floating_point(base_tensor):
            continue

        lora_delta = lora_tensor.detach().float().cpu() - base_tensor.detach().float().cpu()
        full_delta = full_tensor.detach().float().cpu() - base_tensor.detach().float().cpu()
        lora_flat = lora_delta.reshape(-1)
        full_flat = full_delta.reshape(-1)
        layer_dot = torch.dot(lora_flat, full_flat).item()
        layer_lora_norm = torch.linalg.vector_norm(lora_flat).item()
        layer_full_norm = torch.linalg.vector_norm(full_flat).item()
        if layer_lora_norm == 0.0 or layer_full_norm == 0.0:
            continue

        dot_total += layer_dot
        lora_norm_sq += layer_lora_norm * layer_lora_norm
        full_norm_sq += layer_full_norm * layer_full_norm
        records.append(
            {
                "name": name,
                "shape": list(base_tensor.shape),
                "delta_cosine": layer_dot / (layer_lora_norm * layer_full_norm),
                "left_subspace_cosines": _principal_cosines(
                    lora_delta,
                    full_delta,
                    subspace_rank,
                    torch,
                ),
            }
        )

    global_cosine = (
        dot_total / ((lora_norm_sq ** 0.5) * (full_norm_sq ** 0.5))
        if lora_norm_sq and full_norm_sq
        else 0.0
    )
    summary = {
        "tensor_count": len(records),
        "global_delta_cosine": global_cosine,
        "lora_delta_fro_norm": lora_norm_sq ** 0.5,
        "full_delta_fro_norm": full_norm_sq ** 0.5,
    }
    result = {"summary": summary, "tensors": records}
    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _parse_args(argv: Optional[list[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare LoRA and full-update subspaces.")
    parser.add_argument("--base-model-dir", required=True)
    parser.add_argument("--lora-merged-model-dir", required=True)
    parser.add_argument("--full-model-dir", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--include-regex")
    parser.add_argument("--subspace-rank", type=int, default=8)
    return parser.parse_args(argv)


def _import_model_stack() -> tuple[Any, Any]:
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError("Subspace analysis requires torch and transformers.") from exc
    return torch, AutoModelForCausalLM


def _load_state_dict(model_dir: str, AutoModelForCausalLM: Any, torch: Any) -> Dict[str, Any]:
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        device_map="cpu",
        torch_dtype=torch.float32,
        trust_remote_code=True,
    )
    return model.state_dict()


def _principal_cosines(left: Any, right: Any, rank: int, torch: Any) -> list[float]:
    left_matrix = left.reshape(left.shape[0], -1)
    right_matrix = right.reshape(right.shape[0], -1)
    left_u = torch.linalg.svd(left_matrix, full_matrices=False).U[:, :rank]
    right_u = torch.linalg.svd(right_matrix, full_matrices=False).U[:, :rank]
    rank_used = min(left_u.shape[1], right_u.shape[1])
    if rank_used == 0:
        return []
    cosines = torch.linalg.svdvals(left_u[:, :rank_used].T @ right_u[:, :rank_used])
    return cosines.tolist()


if __name__ == "__main__":
    raise SystemExit(main())
