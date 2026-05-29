from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    result = analyze_spectrum(
        base_model_dir=args.base_model_dir,
        tuned_model_dir=args.tuned_model_dir,
        output_json=args.output_json,
        include_regex=args.include_regex,
        top_k=args.top_k,
    )
    print(json.dumps(result["summary"], indent=2))
    return 0


def analyze_spectrum(
    base_model_dir: str,
    tuned_model_dir: str,
    output_json: str,
    include_regex: Optional[str] = None,
    top_k: int = 16,
) -> Dict[str, Any]:
    torch, AutoModelForCausalLM = _import_model_stack()
    pattern = re.compile(include_regex) if include_regex else None
    base = _load_state_dict(base_model_dir, AutoModelForCausalLM, torch)
    tuned = _load_state_dict(tuned_model_dir, AutoModelForCausalLM, torch)

    records = []
    total_fro_sq = 0.0
    weighted_effective_rank = 0.0
    for name, base_tensor in base.items():
        if pattern and not pattern.search(name):
            continue
        tuned_tensor = tuned.get(name)
        if tuned_tensor is None or base_tensor.shape != tuned_tensor.shape:
            continue
        if base_tensor.ndim < 2 or not torch.is_floating_point(base_tensor):
            continue
        delta = (tuned_tensor.detach().float().cpu() - base_tensor.detach().float().cpu())
        fro_norm = torch.linalg.vector_norm(delta).item()
        if fro_norm == 0.0:
            continue
        singular_values = torch.linalg.svdvals(delta)
        effective_rank = _effective_rank(singular_values, torch)
        stable_rank = (fro_norm * fro_norm) / (singular_values[0].item() ** 2)
        total_fro_sq += fro_norm * fro_norm
        weighted_effective_rank += effective_rank * fro_norm * fro_norm
        records.append(
            {
                "name": name,
                "shape": list(delta.shape),
                "fro_norm": fro_norm,
                "stable_rank": stable_rank,
                "effective_rank": effective_rank,
                "top_singular_values": singular_values[:top_k].tolist(),
            }
        )

    summary = {
        "tensor_count": len(records),
        "total_fro_norm": total_fro_sq ** 0.5,
        "fro_weighted_effective_rank": (
            weighted_effective_rank / total_fro_sq if total_fro_sq else 0.0
        ),
    }
    result = {"summary": summary, "tensors": records}
    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _parse_args(argv: Optional[list[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze singular spectra of full weight deltas.")
    parser.add_argument("--base-model-dir", required=True)
    parser.add_argument("--tuned-model-dir", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--include-regex")
    parser.add_argument("--top-k", type=int, default=16)
    return parser.parse_args(argv)


def _import_model_stack() -> tuple[Any, Any]:
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError("Spectrum analysis requires torch and transformers.") from exc
    return torch, AutoModelForCausalLM


def _load_state_dict(model_dir: str, AutoModelForCausalLM: Any, torch: Any) -> Dict[str, Any]:
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        device_map="cpu",
        torch_dtype=torch.float32,
        trust_remote_code=True,
    )
    return model.state_dict()


def _effective_rank(singular_values: Any, torch: Any) -> float:
    total = singular_values.sum()
    if total.item() == 0.0:
        return 0.0
    probabilities = singular_values / total
    entropy = -(probabilities * torch.log(probabilities + 1e-12)).sum()
    return torch.exp(entropy).item()


if __name__ == "__main__":
    raise SystemExit(main())
