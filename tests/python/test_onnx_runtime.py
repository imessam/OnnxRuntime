from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from onnx_runtime_wrapper import (
    OnnxRuntimeSession,
    Provider,
    TrtProfileConfig,
    provider_from_string,
)


def _write_identity(path: Path, dynamic_batch: bool, fp16: bool) -> str:
    elem = TensorProto.FLOAT16 if fp16 else TensorProto.FLOAT
    batch_dim = "batch" if dynamic_batch else 1
    inp = helper.make_tensor_value_info("input", elem, [batch_dim, 3, 8, 8])
    out = helper.make_tensor_value_info("output", elem, [batch_dim, 3, 8, 8])
    node = helper.make_node("Identity", inputs=["input"], outputs=["output"])
    graph = helper.make_graph([node], "synth", [inp], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.save(model, str(path))
    return str(path)


def test_provider_parsing_and_validation(tmp_path: Path) -> None:
    assert provider_from_string("TRT") == Provider.TENSORRT
    assert provider_from_string("cuda") == Provider.CUDA
    with pytest.raises(ValueError):
        provider_from_string("rocm")

    model = _write_identity(tmp_path / "m.onnx", True, False)
    with pytest.raises(ValueError):
        OnnxRuntimeSession(model, device="tpu")
    with pytest.raises(FileNotFoundError):
        OnnxRuntimeSession(str(tmp_path / "missing.onnx"), device="cpu")


def test_fp32_fp16_and_static_batch_one(tmp_path: Path) -> None:
    dyn_f32 = _write_identity(tmp_path / "dyn_f32.onnx", True, False)
    dyn_f16 = _write_identity(tmp_path / "dyn_f16.onnx", True, True)
    stat_f32 = _write_identity(tmp_path / "stat.onnx", False, False)

    profile = TrtProfileConfig(height=8, width=8)
    sess32 = OnnxRuntimeSession(dyn_f32, device="cpu", provider="cpu", trt_profile=profile)
    assert not sess32.has_static_batch_one()
    assert sess32.get_input_name() == "input"
    assert sess32.get_output_names() == ["output"]
    assert sess32.get_active_provider() == "CPUExecutionProvider"
    sess32.warmup(run_on_cpu=True)

    sample = np.full((2, 3, 8, 8), 1.5, dtype=np.float32)
    outs32 = sess32.run(sample)
    assert outs32[0].dtype == np.float32 and np.allclose(outs32[0], 1.5)

    sess16 = OnnxRuntimeSession(dyn_f16, device="cpu", provider=Provider.CPU)
    outs16 = sess16.run(sample)
    assert outs16[0].dtype == np.float32 and np.allclose(outs16[0], 1.5, atol=1e-2)

    sess_stat = OnnxRuntimeSession(stat_f32, device="cpu", provider=Provider.CPU)
    assert sess_stat.has_static_batch_one()
