from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import onnxruntime as ort

from .types import Provider, TrtProfileConfig, provider_from_string

logger = logging.getLogger(__name__)


def _format_shape(name: str, batch: int, channels: int, height: int, width: int) -> str:
    return f"{name}:{batch}x{channels}x{height}x{width}"


def _ort_type_to_numpy_dtype(ort_type: str) -> np.dtype:
    mapping = {
        "tensor(float16)": np.float16,
        "tensor(float)": np.float32,
        "tensor(double)": np.float64,
        "tensor(int8)": np.int8,
        "tensor(int16)": np.int16,
        "tensor(int32)": np.int32,
        "tensor(int64)": np.int64,
        "tensor(uint8)": np.uint8,
    }
    return np.dtype(mapping.get(ort_type, np.float32))


class OnnxRuntimeSession:
    """Unified ONNX Runtime session supporting TensorRT V2 profiles, CUDA, CPU, and FP16 I/O."""

    def __init__(
        self,
        model_path: str,
        device: str = "gpu",
        provider: Union[Provider, str] = Provider.AUTO,
        trt_cache_path: Optional[str] = None,
        trt_profile: Optional[TrtProfileConfig] = None,
        auto_warmup: bool = True,
    ) -> None:
        device_norm = device.strip().lower()
        if device_norm not in {"gpu", "cpu"}:
            raise ValueError(f"Unsupported device '{device}'. Expected 'gpu' or 'cpu'.")
        if not Path(model_path).exists():
            raise FileNotFoundError(f"OnnxRuntimeSession: model not found: {model_path}")

        self.provider_filter = (
            provider if isinstance(provider, Provider) else provider_from_string(provider)
        )
        self.trt_cache_path = trt_cache_path or ""
        self.trt_profile = trt_profile or TrtProfileConfig()

        providers = self._select_providers(device_norm)
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(model_path, sess_options=sess_opts, providers=providers)
        active = self.session.get_providers()
        self.active_provider = active[0] if active else "CPUExecutionProvider"

        input_meta = self.session.get_inputs()[0]
        self.input_info = input_meta
        self.input_name: str = input_meta.name
        self.input_shape: List[Union[int, str, None]] = list(input_meta.shape)
        self.input_type: str = input_meta.type
        self.input_dtype: np.dtype = _ort_type_to_numpy_dtype(input_meta.type)
        self.output_names: List[str] = [out.name for out in self.session.get_outputs()]

        logger.info(
            "Loaded %s provider=%s input=%s shape=%s type=%s",
            model_path,
            self.active_provider,
            self.input_name,
            self.input_shape,
            self.input_type,
        )

        if auto_warmup:
            self.warmup(run_on_cpu=False)

    def _build_trt_provider(self) -> Tuple[str, dict]:
        opts: dict = {"trt_fp16_enable": True}
        if self.trt_cache_path:
            os.makedirs(self.trt_cache_path, exist_ok=True)
            opts["trt_engine_cache_enable"] = True
            opts["trt_engine_cache_path"] = self.trt_cache_path
        prof = self.trt_profile
        if prof.height > 0 and prof.width > 0 and prof.channels > 0 and prof.input_name:
            opts["trt_profile_min_shapes"] = _format_shape(
                prof.input_name, prof.min_batch, prof.channels, prof.height, prof.width
            )
            opts["trt_profile_opt_shapes"] = _format_shape(
                prof.input_name, prof.opt_batch, prof.channels, prof.height, prof.width
            )
            opts["trt_profile_max_shapes"] = _format_shape(
                prof.input_name, prof.max_batch, prof.channels, prof.height, prof.width
            )
        return ("TensorrtExecutionProvider", opts)

    def _select_providers(self, device_norm: str) -> List[Union[str, Tuple[str, dict]]]:
        if device_norm == "cpu" or self.provider_filter == Provider.CPU:
            return ["CPUExecutionProvider"]

        available = set(ort.get_available_providers())
        providers: List[Union[str, Tuple[str, dict]]] = []
        if self.provider_filter == Provider.CUDA:
            if "CUDAExecutionProvider" in available:
                providers.append("CUDAExecutionProvider")
        else:
            if "TensorrtExecutionProvider" in available:
                providers.append(self._build_trt_provider())
            if "CUDAExecutionProvider" in available:
                providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
        return providers

    def has_static_batch_one(self) -> bool:
        return len(self.input_shape) > 0 and self.input_shape[0] == 1

    def warmup(self, run_on_cpu: bool = False) -> None:
        if not run_on_cpu and self.active_provider == "CPUExecutionProvider":
            return
        if len(self.input_shape) != 4:
            return
        channels = (
            int(self.input_shape[1])
            if isinstance(self.input_shape[1], int) and self.input_shape[1] > 0
            else (self.trt_profile.channels or 3)
        )
        height = (
            int(self.input_shape[2])
            if isinstance(self.input_shape[2], int) and self.input_shape[2] > 0
            else (self.trt_profile.height or 224)
        )
        width = (
            int(self.input_shape[3])
            if isinstance(self.input_shape[3], int) and self.input_shape[3] > 0
            else (self.trt_profile.width or 224)
        )
        dummy = np.zeros((1, channels, height, width), dtype=np.float32)
        self.run(dummy)

    def run(
        self, input_data: np.ndarray, cast_outputs_f32: bool = True
    ) -> List[np.ndarray]:
        feed = np.ascontiguousarray(input_data)
        if feed.dtype != self.input_dtype:
            feed = feed.astype(self.input_dtype)
        outputs = self.session.run(self.output_names, {self.input_name: feed})
        if cast_outputs_f32:
            return [np.asarray(out, dtype=np.float32) for out in outputs]
        return outputs

    def get_input_shape(self) -> list:
        return list(self.input_shape)

    def get_input_name(self) -> str:
        return self.input_name

    def get_output_names(self) -> List[str]:
        return list(self.output_names)

    def get_active_provider(self) -> str:
        return self.active_provider

    def get_inputs(self) -> list:
        return self.session.get_inputs()
