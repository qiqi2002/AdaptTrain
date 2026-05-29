from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from lora_filter.data import build_messages


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    generate_file(
        model_dir=args.model_dir,
        prompts_file=args.prompts_file,
        output_file=args.output_file,
        adapter_dir=args.adapter_dir,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )
    return 0


def generate_file(
    model_dir: str,
    prompts_file: str,
    output_file: str,
    adapter_dir: Optional[str] = None,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
) -> None:
    stack = _import_generation_stack()
    tokenizer = stack["AutoTokenizer"].from_pretrained(model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = stack["AutoModelForCausalLM"].from_pretrained(
        model_dir,
        device_map="auto",
        torch_dtype=stack["torch"].bfloat16,
        trust_remote_code=True,
    )
    if adapter_dir:
        model = stack["PeftModel"].from_pretrained(model, adapter_dir)
    model.eval()

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for example in _read_jsonl(prompts_file):
            prompt = _format_prompt(example, tokenizer)
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            generate_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": tokenizer.eos_token_id,
            }
            if temperature > 0:
                generate_kwargs["do_sample"] = True
                generate_kwargs["temperature"] = temperature
            else:
                generate_kwargs["do_sample"] = False
            outputs = model.generate(**inputs, **generate_kwargs)
            generated = tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[-1] :],
                skip_special_tokens=True,
            )
            record = dict(example)
            record["model_output"] = generated.strip()
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _parse_args(argv: Optional[list[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate JSONL outputs for domain/safety evals.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--prompts-file", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--adapter-dir")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    return parser.parse_args(argv)


def _import_generation_stack() -> Dict[str, Any]:
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Generation requires torch, transformers, and peft.") from exc
    return {
        "torch": torch,
        "PeftModel": PeftModel,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
    }


def _read_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)


def _format_prompt(example: Dict[str, Any], tokenizer: Any) -> str:
    if "messages" in example:
        messages = build_messages(example)
    else:
        prompt = example.get("prompt") or example.get("question") or example.get("instruction")
        if not isinstance(prompt, str):
            raise ValueError("Eval record needs messages, prompt, question, or instruction")
        messages = [{"role": "user", "content": prompt}]
    kwargs = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


if __name__ == "__main__":
    raise SystemExit(main())
