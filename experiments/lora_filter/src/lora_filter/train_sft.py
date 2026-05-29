from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any, Dict, Optional

from lora_filter.config import ExperimentConfig, as_dict, load_experiment_config
from lora_filter.data import build_messages, coerce_sft_text


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    cfg = load_experiment_config(args.config)
    run_sft(cfg)
    return 0


def run_sft(cfg: ExperimentConfig) -> None:
    stack = _import_ml_stack()
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "resolved_config.json").write_text(
        json.dumps(as_dict(cfg), indent=2),
        encoding="utf-8",
    )

    tokenizer = stack["AutoTokenizer"].from_pretrained(
        cfg.model.base_model,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = _load_model(cfg, stack)
    model = _prepare_model_for_mode(model, cfg, stack)

    train_dataset = _load_and_tokenize_dataset(
        cfg.data.train_file,
        cfg,
        tokenizer,
        stack,
        split_name="train",
        max_samples=cfg.data.max_train_samples,
    )
    eval_dataset = None
    if cfg.data.eval_file:
        eval_dataset = _load_and_tokenize_dataset(
            cfg.data.eval_file,
            cfg,
            tokenizer,
            stack,
            split_name="eval",
            max_samples=cfg.data.max_eval_samples,
        )

    data_collator = stack["DataCollatorForLanguageModeling"](tokenizer=tokenizer, mlm=False)
    training_args = _build_training_args(cfg, stack, has_eval=eval_dataset is not None)
    trainer = stack["Trainer"](
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    train_result = trainer.train()
    trainer.save_model(str(output_dir / "final_model"))
    tokenizer.save_pretrained(str(output_dir / "final_model"))

    if cfg.mode == "lora_only":
        model.save_pretrained(str(output_dir / "final_adapter"))

    metrics = dict(train_result.metrics)
    metrics_path = output_dir / "train_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def _parse_args(argv: Optional[list[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an SFT experiment for LoRA-filter tests.")
    parser.add_argument("--config", required=True, help="Path to a JSON experiment config.")
    return parser.parse_args(argv)


def _import_ml_stack() -> Dict[str, Any]:
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig as PeftLoraConfig
        from peft import PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments
    except ImportError as exc:
        raise RuntimeError(
            "Training requires torch, transformers, datasets, and peft. "
            "Install the GPU environment before running train_sft.py."
        ) from exc

    return {
        "torch": torch,
        "load_dataset": load_dataset,
        "PeftLoraConfig": PeftLoraConfig,
        "PeftModel": PeftModel,
        "get_peft_model": get_peft_model,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
        "DataCollatorForLanguageModeling": DataCollatorForLanguageModeling,
        "Trainer": Trainer,
        "TrainingArguments": TrainingArguments,
    }


def _load_model(cfg: ExperimentConfig, stack: Dict[str, Any]) -> Any:
    kwargs: Dict[str, Any] = {
        "trust_remote_code": cfg.model.trust_remote_code,
        "torch_dtype": _torch_dtype(cfg.model.torch_dtype, stack),
    }
    if cfg.model.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=_torch_dtype(cfg.model.torch_dtype, stack),
        )
        kwargs["device_map"] = "auto"
    else:
        kwargs["device_map"] = "auto"

    return stack["AutoModelForCausalLM"].from_pretrained(cfg.model.base_model, **kwargs)


def _prepare_model_for_mode(model: Any, cfg: ExperimentConfig, stack: Dict[str, Any]) -> Any:
    if cfg.mode == "full_ft":
        _set_all_trainable(model, True)
        return model

    if cfg.mode == "lora_only":
        peft_config = stack["PeftLoraConfig"](
            r=cfg.lora.r,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            target_modules=list(cfg.lora.target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        )
        return stack["get_peft_model"](model, peft_config)

    if not cfg.lora.warm_start_adapter:
        raise ValueError(f"{cfg.mode} requires lora.warm_start_adapter")

    model = stack["PeftModel"].from_pretrained(
        model,
        cfg.lora.warm_start_adapter,
        is_trainable=(cfg.mode == "lora_kept_full"),
    )

    if cfg.mode == "lora_merge_full":
        merged = model.merge_and_unload()
        _set_all_trainable(merged, True)
        return merged

    _set_all_trainable(model, True)
    _freeze_lora_parameters(model)
    return model


def _load_and_tokenize_dataset(
    data_file: str,
    cfg: ExperimentConfig,
    tokenizer: Any,
    stack: Dict[str, Any],
    split_name: str,
    max_samples: Optional[int],
) -> Any:
    dataset = stack["load_dataset"]("json", data_files={split_name: data_file})[split_name]
    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    def preprocess(batch: Dict[str, list[Any]]) -> Dict[str, Any]:
        examples = [_row_from_batch(batch, index) for index in range(len(next(iter(batch.values()))))]
        texts = [_format_training_text(example, cfg, tokenizer) for example in examples]
        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=cfg.training.max_seq_length,
            padding=False,
        )
        tokenized["labels"] = [list(input_ids) for input_ids in tokenized["input_ids"]]
        return tokenized

    return dataset.map(preprocess, batched=True, remove_columns=dataset.column_names)


def _format_training_text(example: Dict[str, Any], cfg: ExperimentConfig, tokenizer: Any) -> str:
    if cfg.data.text_field or isinstance(example.get("text"), str):
        return coerce_sft_text(example, text_field=cfg.data.text_field)

    messages = build_messages(example)
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": False,
    }
    if cfg.model.chat_template_mode == "qwen_non_thinking":
        kwargs["enable_thinking"] = False
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


def _build_training_args(cfg: ExperimentConfig, stack: Dict[str, Any], has_eval: bool) -> Any:
    training_args_cls = stack["TrainingArguments"]
    signature = inspect.signature(training_args_cls.__init__)
    kwargs: Dict[str, Any] = {
        "output_dir": cfg.output_dir,
        "num_train_epochs": cfg.training.num_train_epochs,
        "per_device_train_batch_size": cfg.training.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.training.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.training.gradient_accumulation_steps,
        "learning_rate": _learning_rate_for_mode(cfg),
        "warmup_ratio": cfg.training.warmup_ratio,
        "weight_decay": cfg.training.weight_decay,
        "logging_steps": cfg.training.logging_steps,
        "save_steps": cfg.training.save_steps,
        "save_total_limit": cfg.training.save_total_limit,
        "bf16": cfg.training.bf16,
        "gradient_checkpointing": cfg.training.gradient_checkpointing,
        "seed": cfg.training.seed,
        "report_to": "none",
    }
    if has_eval:
        eval_key = "eval_strategy" if "eval_strategy" in signature.parameters else "evaluation_strategy"
        kwargs[eval_key] = "steps"
        kwargs["eval_steps"] = cfg.training.eval_steps
    return training_args_cls(**kwargs)


def _learning_rate_for_mode(cfg: ExperimentConfig) -> float:
    if cfg.mode == "lora_only":
        return cfg.training.lora_learning_rate
    return cfg.training.learning_rate


def _row_from_batch(batch: Dict[str, list[Any]], index: int) -> Dict[str, Any]:
    return {key: values[index] for key, values in batch.items()}


def _torch_dtype(name: str, stack: Dict[str, Any]) -> Any:
    torch = stack["torch"]
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {name}")


def _set_all_trainable(model: Any, trainable: bool) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = trainable


def _freeze_lora_parameters(model: Any) -> None:
    for name, parameter in model.named_parameters():
        if "lora_" in name:
            parameter.requires_grad = False


if __name__ == "__main__":
    raise SystemExit(main())
