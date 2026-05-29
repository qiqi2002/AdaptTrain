from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    merge_lora(
        base_model_dir=args.base_model_dir,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
    )
    return 0


def merge_lora(base_model_dir: str, adapter_dir: str, output_dir: str) -> None:
    stack = _import_merge_stack()
    tokenizer = stack["AutoTokenizer"].from_pretrained(base_model_dir, trust_remote_code=True)
    model = stack["AutoModelForCausalLM"].from_pretrained(
        base_model_dir,
        device_map="auto",
        torch_dtype=stack["torch"].bfloat16,
        trust_remote_code=True,
    )
    peft_model = stack["PeftModel"].from_pretrained(model, adapter_dir)
    merged = peft_model.merge_and_unload()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(output_path), safe_serialization=True)
    tokenizer.save_pretrained(str(output_path))


def _parse_args(argv: Optional[list[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge a LoRA adapter into its base model.")
    parser.add_argument("--base-model-dir", required=True)
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args(argv)


def _import_merge_stack() -> Dict[str, Any]:
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("LoRA merge requires torch, transformers, and peft.") from exc
    return {
        "torch": torch,
        "PeftModel": PeftModel,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
    }


if __name__ == "__main__":
    raise SystemExit(main())
