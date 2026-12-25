from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Provider(str, Enum):
    AUTO = "auto"
    TENSORRT = "tensorrt"
    CUDA = "cuda"
    CPU = "cpu"


@dataclass
class TrtProfileConfig:
    min_batch: int = 1
    opt_batch: int = 16
    max_batch: int = 32
    channels: int = 3
    height: int = 0
    width: int = 0
    input_name: str = "input"


def provider_from_string(value: str) -> Provider:
    lower = value.strip().lower()
    if lower in ("", "auto"):
        return Provider.AUTO
    if lower in ("tensorrt", "trt"):
        return Provider.TENSORRT
    if lower in ("cuda", "gpu"):
        return Provider.CUDA
    if lower == "cpu":
        return Provider.CPU
    raise ValueError(
        f"Unsupported provider '{value}'. Expected auto, tensorrt, cuda, or cpu."
    )
