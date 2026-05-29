from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


VALID_EXPERIMENT_MODES = {
    "lora_only",
    "full_ft",
    "lora_merge_full",
    "lora_kept_full",
}


@dataclass(frozen=True)
class ModelConfig:
    base_model: str
    chat_template_mode: str = "qwen_non_thinking"
    torch_dtype: str = "bfloat16"
    trust_remote_code: bool = True
    load_in_4bit: bool = False


@dataclass(frozen=True)
class DataConfig:
    train_file: str
    eval_file: Optional[str] = None
    text_field: Optional[str] = None
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None


@dataclass(frozen=True)
class LoraConfig:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    warm_start_adapter: Optional[str] = None


@dataclass(frozen=True)
class TrainingConfig:
    max_seq_length: int = 2048
    num_train_epochs: float = 1.0
    learning_rate: float = 2e-5
    lora_learning_rate: float = 1e-4
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    logging_steps: int = 10
    save_steps: int = 200
    eval_steps: int = 200
    save_total_limit: int = 2
    bf16: bool = True
    gradient_checkpointing: bool = True
    seed: int = 42


@dataclass(frozen=True)
class EvalConfig:
    domain_eval_file: Optional[str] = None
    safety_eval_file: Optional[str] = None
    general_eval_file: Optional[str] = None
    max_new_tokens: int = 512
    temperature: float = 0.0


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_name: str
    mode: str
    output_dir: str
    model: ModelConfig
    data: DataConfig
    lora: LoraConfig = field(default_factory=LoraConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


def load_json(path: str | Path) -> Dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    raw = load_json(path)
    mode = _required_str(raw, "mode")
    if mode not in VALID_EXPERIMENT_MODES:
        allowed = ", ".join(sorted(VALID_EXPERIMENT_MODES))
        raise ValueError(f"Unknown experiment mode '{mode}'. Expected one of: {allowed}")

    model_raw = dict(raw.get("model", {}))
    data_raw = dict(raw.get("data", {}))
    lora_raw = dict(raw.get("lora", {}))
    training_raw = dict(raw.get("training", {}))
    eval_raw = dict(raw.get("eval", {}))

    model_raw.setdefault("base_model", raw.get("base_model"))
    data_raw.setdefault("train_file", raw.get("train_file"))
    data_raw.setdefault("eval_file", raw.get("eval_file"))

    model = ModelConfig(**_drop_none(model_raw))
    data = DataConfig(**_drop_none(data_raw))
    lora = LoraConfig(**_normalise_lora(_drop_none(lora_raw)))
    training = TrainingConfig(**_drop_none(training_raw))
    eval_config = EvalConfig(**_drop_none(eval_raw))

    return ExperimentConfig(
        experiment_name=_required_str(raw, "experiment_name"),
        mode=mode,
        output_dir=_required_str(raw, "output_dir"),
        model=model,
        data=data,
        lora=lora,
        training=training,
        eval=eval_config,
    )


def as_dict(config: ExperimentConfig) -> Dict[str, Any]:
    return {
        "experiment_name": config.experiment_name,
        "mode": config.mode,
        "output_dir": config.output_dir,
        "model": _dataclass_dict(config.model),
        "data": _dataclass_dict(config.data),
        "lora": _dataclass_dict(config.lora),
        "training": _dataclass_dict(config.training),
        "eval": _dataclass_dict(config.eval),
    }


def _required_str(raw: Dict[str, Any], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing required string field: {key}")
    return value


def _drop_none(raw: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in raw.items() if value is not None}


def _normalise_lora(raw: Dict[str, Any]) -> Dict[str, Any]:
    if "target_modules" in raw:
        raw["target_modules"] = tuple(_string_iterable(raw["target_modules"], "target_modules"))
    return raw


def _string_iterable(value: Any, key: str) -> Iterable[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{key} must be a list of strings")
    return value


def _dataclass_dict(instance: Any) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in instance.__dict__.items():
        if isinstance(value, tuple):
            result[key] = list(value)
        else:
            result[key] = value
    return result
