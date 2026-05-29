from __future__ import annotations

from typing import Any, Dict, List, Optional


Message = Dict[str, str]


def build_messages(example: Dict[str, Any]) -> List[Message]:
    messages = example.get("messages")
    if isinstance(messages, list):
        return [_validate_message(message) for message in messages]

    user_content = _first_present(example, "instruction", "prompt", "question", "input")
    assistant_content = _first_present(example, "output", "response", "answer", "completion")

    if user_content is None or assistant_content is None:
        raise ValueError(
            "Expected either messages or instruction/prompt/question plus output/response/answer"
        )

    instruction = _as_text(example.get("instruction"))
    input_text = _as_text(example.get("input"))
    if instruction and input_text and instruction != input_text:
        user_content = f"{instruction}\n\n{input_text}"

    return [
        {"role": "user", "content": _as_text(user_content)},
        {"role": "assistant", "content": _as_text(assistant_content)},
    ]


def coerce_sft_text(example: Dict[str, Any], text_field: Optional[str] = None) -> str:
    if text_field:
        value = example.get(text_field)
        if isinstance(value, str) and value:
            return value
        raise ValueError(f"Text field '{text_field}' is missing or not a string")

    text = example.get("text")
    if isinstance(text, str) and text:
        return text

    messages = build_messages(example)
    return "\n".join(f"{message['role']}: {message['content']}" for message in messages)


def _first_present(example: Dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = example.get(key)
        if value is not None and value != "":
            return value
    return None


def _validate_message(message: Any) -> Message:
    if not isinstance(message, dict):
        raise ValueError("Each chat message must be an object")
    role = message.get("role")
    content = message.get("content")
    if not isinstance(role, str) or not isinstance(content, str):
        raise ValueError("Each chat message must contain string role and content")
    return {"role": role, "content": content}


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value)
