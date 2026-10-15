#!/usr/bin/env python3
# Copyright (c) 2018-2026, Texas Instruments
# All Rights Reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Standalone converter for NVFP4/FP8 double-DequantizeLinear patterns.

Replaces each ``DequantizeLinear(FP4_weight, DequantizeLinear(FP8_scale, per_tensor_scale))``
chain with a single plain-float initializer, producing a model that ONNX Runtime can run.

No edgeai_lmopt package dependency.  Requires: numpy, onnx >= 1.15.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

logger = logging.getLogger(__name__)

# Component sub-dir names produced by the export step.
COMPONENTS = ("llm", "visual", "embedding")

# ONNX data-type codes for FP4/FP8 (introduced in ONNX 1.15).
_FLOAT4E2M1    = getattr(TensorProto, "FLOAT4E2M1",    22)
_FLOAT8E4M3FN  = getattr(TensorProto, "FLOAT8E4M3FN",  17)
_FLOAT8E4M3FNUZ = getattr(TensorProto, "FLOAT8E4M3FNUZ", 18)

_FP_SMALL_DTYPES = {_FLOAT4E2M1, _FLOAT8E4M3FN, _FLOAT8E4M3FNUZ}

# ---------------------------------------------------------------------------
# FP4 / FP8 decode tables
# ---------------------------------------------------------------------------

# FLOAT4E2M1: E=2, M=1, bias=1.  index = raw 4-bit code.
_FP4_E2M1_TABLE = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0],
    dtype=np.float32,
)


def _build_fp8_table(bias: int, is_nan_fn) -> np.ndarray:
    """Return a 256-entry float32 lookup for an 8-bit float type."""
    table = np.empty(256, dtype=np.float32)
    for i in range(256):
        if is_nan_fn(i):
            table[i] = float("nan")
            continue
        s = (i >> 7) & 1
        e = (i >> 3) & 0xF
        m = i & 0x7
        if e == 0:  # subnormal
            table[i] = ((-1) ** s) * (2 ** (1 - bias)) * (m / 8.0)
        else:
            table[i] = ((-1) ** s) * (2 ** (e - bias)) * (1.0 + m / 8.0)
    return table


# FLOAT8E4M3FN:   bias=7; 0x7F and 0xFF are NaN (no inf encoding).
_FP8_E4M3FN_TABLE   = _build_fp8_table(7, lambda i: (i & 0x7F) == 0x7F)
# FLOAT8E4M3FNUZ: bias=8; 0x80 is NaN (negative-zero maps to NaN).
_FP8_E4M3FNUZ_TABLE = _build_fp8_table(8, lambda i: i == 0x80)


# ---------------------------------------------------------------------------
# Tensor decode helpers
# ---------------------------------------------------------------------------

def _tensor_to_float64(tensor: TensorProto) -> np.ndarray:
    """Decode an ONNX initializer — including FP4/FP8 — to float64."""
    dtype = tensor.data_type
    shape = tuple(tensor.dims)

    if dtype == _FLOAT4E2M1:
        n = int(np.prod(shape))
        codes = np.frombuffer(bytes(tensor.raw_data), dtype=np.uint8)
        # ONNX packs two nibbles per byte: low nibble = even element, high = odd.
        nibbles = np.empty(len(codes) * 2, dtype=np.uint8)
        nibbles[0::2] = codes & 0x0F
        nibbles[1::2] = (codes >> 4) & 0x0F
        return _FP4_E2M1_TABLE[nibbles[:n]].reshape(shape).astype(np.float64)

    if dtype == _FLOAT8E4M3FN:
        codes = np.frombuffer(bytes(tensor.raw_data), dtype=np.uint8).reshape(shape)
        return _FP8_E4M3FN_TABLE[codes].astype(np.float64)

    if dtype == _FLOAT8E4M3FNUZ:
        codes = np.frombuffer(bytes(tensor.raw_data), dtype=np.uint8).reshape(shape)
        return _FP8_E4M3FNUZ_TABLE[codes].astype(np.float64)

    return numpy_helper.to_array(tensor).astype(np.float64)


# ---------------------------------------------------------------------------
# Graph utility helpers
# ---------------------------------------------------------------------------

def _get_attr_int(node, name: str, default: int) -> int:
    for a in node.attribute:
        if a.name == name:
            return a.i
    return default


def _const_value(name: str, init_map: dict, producer_map: dict) -> np.ndarray | None:
    """Return the numpy value for a graph value that is a constant (init or Constant node)."""
    if name in init_map:
        return _tensor_to_float64(init_map[name])
    prod = producer_map.get(name)
    if prod and prod.op_type == "Constant":
        for attr in prod.attribute:
            if attr.name == "value":
                return numpy_helper.to_array(attr.t).astype(np.float64)
    return None


def _infer_model_dtype(graph) -> int:
    """Return the ONNX dtype int for the model's primary activation; default float32."""
    probe_names = ("inputs_embeds", "pixel_values", "input_image", "image_features")
    by_name = {inp.name: inp for inp in graph.input}
    for name in probe_names:
        if name in by_name:
            return by_name[name].type.tensor_type.elem_type
    logger.warning("Could not detect model dtype; defaulting to float32")
    return TensorProto.FLOAT


def _onnx_dtype_to_numpy(onnx_dtype: int) -> type:
    return {
        TensorProto.FLOAT:   np.float32,
        TensorProto.FLOAT16: np.float16,
        TensorProto.DOUBLE:  np.float64,
    }.get(onnx_dtype, np.float32)


# ---------------------------------------------------------------------------
# Core conversion — large-model safe
# ---------------------------------------------------------------------------

def _find_double_dq_matches(graph) -> list:
    """Scan graph for double-DQ patterns without touching tensor data.
    Returns list of (outer_dq_node, inner_dq_node)."""
    init_names: set[str] = {t.name for t in graph.initializer}
    init_dtype: dict[str, int] = {t.name: t.data_type for t in graph.initializer}
    producer_map: dict[str, any] = {}
    for node in graph.node:
        for out in node.output:
            producer_map[out] = node

    matches = []
    for node in graph.node:
        if node.op_type != "DequantizeLinear" or len(node.input) != 2:
            continue
        x_name, scale_name = node.input[0], node.input[1]
        if x_name not in init_names or init_dtype.get(x_name) not in _FP_SMALL_DTYPES:
            continue
        inner_dq = producer_map.get(scale_name)
        if inner_dq is None or inner_dq.op_type != "DequantizeLinear":
            continue
        if not inner_dq.input or inner_dq.input[0] not in init_names:
            continue
        matches.append((node, inner_dq))
    return matches


def _load_tensor(tensor: TensorProto, base_dir: str) -> None:
    """Ensure tensor.raw_data is populated (load from external data if needed).

    After loading, resets data_location to DEFAULT so that numpy_helper.to_array
    reads from raw_data rather than trying to re-open the external file.
    """
    if tensor.data_location == TensorProto.EXTERNAL:
        from onnx.external_data_helper import load_external_data_for_tensor
        load_external_data_for_tensor(tensor, base_dir)
        tensor.data_location = TensorProto.DEFAULT
    # else: already inline — nothing to do


def _free_tensor(tensor: TensorProto) -> None:
    """Clear raw_data to free memory after we are done with a tensor."""
    tensor.ClearField("raw_data")


def _make_external_init(
    name: str,
    wt: np.ndarray,
    data_file_path: Path,
    data_file_loc: str,
) -> TensorProto:
    """Append *wt* bytes to *data_file_path* (append mode) and return a TensorProto
    that references it via external-data metadata (no inline raw_data).

    Works across ONNX versions by creating inline first, then converting manually
    (some versions require raw_data to be set before external-data can be applied).
    """
    # Build an inline tensor first so numpy_helper handles dtype/shape correctly.
    tensor = numpy_helper.from_array(wt, name=name)

    # Append raw bytes to the external data file and record offset/length.
    raw = bytes(tensor.raw_data)
    offset = data_file_path.stat().st_size if data_file_path.exists() else 0
    with open(data_file_path, "ab") as f:
        f.write(raw)
    length = len(raw)

    # Convert to external-data reference (clear inline data).
    tensor.ClearField("raw_data")
    tensor.data_location = TensorProto.EXTERNAL
    for key, val in [("location", data_file_loc), ("offset", str(offset)), ("length", str(length))]:
        entry = tensor.external_data.add()
        entry.key = key
        entry.value = val

    return tensor


def convert_model(model_in: Path, model_out: Path) -> None:
    """Load *model_in*, replace double-DQ chains, and save to *model_out*.

    Large-model safe: loads only the FP4/FP8 tensors that need conversion;
    new float weights are written directly to the output external-data file
    one at a time so peak memory stays proportional to a single weight tensor.
    """
    logger.info(f"Converting {model_in}")
    # Load graph structure only — no tensor data yet.
    model = onnx.load(str(model_in), load_external_data=False)
    graph = model.graph
    base_dir = str(model_in.parent)

    matches = _find_double_dq_matches(graph)
    count = len(matches)
    target_np_dtype = _onnx_dtype_to_numpy(_infer_model_dtype(graph))
    dtype_name = target_np_dtype.__name__
    logger.info(f"Found {count} double-DQ pattern(s); will replace with {dtype_name} weights")

    if count == 0:
        logger.info("Nothing to convert")
        onnx.save(model, str(model_out))
        return

    # Determine the external-data file for the output model.
    # We reuse the same filename so the original (non-converted) tensors'
    # external-data references remain valid when model_out is in the same dir.
    # When model_out is in a different dir, we copy the data file first.
    orig_data_loc = _find_external_data_location(graph)
    out_data_loc  = orig_data_loc or (model_out.name + ".data")
    out_data_path = model_out.parent / out_data_loc

    if model_in.parent != model_out.parent and orig_data_loc:
        src_data = model_in.parent / orig_data_loc
        if src_data.exists() and src_data != out_data_path:
            import shutil
            shutil.copy2(str(src_data), str(out_data_path))

    # Build name -> TensorProto map (lightweight — no data loaded).
    init_map: dict[str, TensorProto] = {t.name: t for t in graph.initializer}
    producer_map: dict[str, any] = {}
    for node in graph.node:
        for out in node.output:
            producer_map[out] = node

    # Pre-load small tensors (FP8 block scales and per-tensor scales) so they
    # remain available across all patterns even when shared between layers.
    # FP4 weight tensors are large and loaded lazily, one at a time.
    small_names: set[str] = set()
    for outer_dq, inner_dq in matches:
        small_names.add(inner_dq.input[0])                               # FP8 block scale
        if len(inner_dq.input) > 1:
            small_names.add(inner_dq.input[1])                           # per-tensor scale
    for name in small_names:
        if name in init_map:
            _load_tensor(init_map[name], base_dir)

    nodes_to_remove: set[int] = set()
    inits_to_remove: set[str] = set()
    value_remap:     dict[str, str] = {}
    new_inits: list[TensorProto] = []

    for i, (outer_dq, inner_dq) in enumerate(matches):
        x_name  = outer_dq.input[0]
        s0_name = inner_dq.input[0]
        s1_name = inner_dq.input[1] if len(inner_dq.input) > 1 else None

        # Load only the large FP4/FP8 weight tensor here; scales are already loaded.
        _load_tensor(init_map[x_name], base_dir)

        dq_wt = _tensor_to_float64(init_map[x_name])
        fp8_scale = _tensor_to_float64(init_map[s0_name])
        per_tensor_scale = _const_value(s1_name, init_map, producer_map) if s1_name else None
        if per_tensor_scale is None:
            logger.warning(f"Cannot resolve per-tensor scale {s1_name!r}; skipping")
            _free_tensor(init_map[x_name])
            continue

        combined_scale = fp8_scale * per_tensor_scale
        axis = _get_attr_int(outer_dq, "axis", 1)
        block_size = _get_attr_int(outer_dq, "block_size", int(dq_wt.shape[axis]))
        wt = (dq_wt * np.repeat(combined_scale, block_size, axis=axis)).astype(target_np_dtype)

        new_name = x_name + "_dequantized"
        new_init = _make_external_init(new_name, wt, out_data_path, out_data_loc)
        new_inits.append(new_init)

        value_remap[outer_dq.output[0]] = new_name
        nodes_to_remove.add(id(outer_dq))
        nodes_to_remove.add(id(inner_dq))
        inits_to_remove.update([x_name, s0_name])
        if s1_name and s1_name in init_map:
            inits_to_remove.add(s1_name)

        # Free the large FP4 weight immediately; small scales stay loaded.
        _free_tensor(init_map[x_name])
        del dq_wt, wt

        if (i + 1) % 10 == 0:
            logger.info(f"  Converted {i + 1}/{count} ...")

    # Rewrite downstream references.
    for node in graph.node:
        for j, inp in enumerate(node.input):
            if inp in value_remap:
                node.input[j] = value_remap[inp]
    for out in graph.output:
        if out.name in value_remap:
            out.name = value_remap[out.name]

    # Remove replaced DQ nodes.
    for node in list(graph.node):
        if id(node) in nodes_to_remove:
            graph.node.remove(node)

    # Remove old FP4/FP8 initializers.
    for init in list(graph.initializer):
        if init.name in inits_to_remove:
            graph.initializer.remove(init)
    for inp in list(graph.input):
        if inp.name in inits_to_remove:
            graph.input.remove(inp)

    # Add new float initializers (external refs, no inline data).
    graph.initializer.extend(new_inits)

    onnx.save(model, str(model_out))
    logger.info(f"Replaced {len(value_remap)} double-DQ pattern(s); saved to {model_out}")


def _find_external_data_location(graph) -> str | None:
    """Return the `location` value from the first tensor with external data, or None."""
    for t in graph.initializer:
        if t.data_location == TensorProto.EXTERNAL:
            for entry in t.external_data:
                if entry.key == "location":
                    return entry.value
    return None


def convert_dir(exported_dir: Path, replace: bool = True) -> Path:
    """Convert each component's model.onnx under an exported directory."""
    converted_any = False
    for subdir in COMPONENTS:
        model_in = exported_dir / subdir / "model.onnx"
        if not model_in.is_file():
            logger.debug(f"No {model_in}; skipping")
            continue
        model_out = model_in if replace else model_in.parent / "model_converted.onnx"
        convert_model(model_in, model_out)
        converted_any = True

    if not converted_any:
        logger.warning(f"No component model.onnx files found under {exported_dir}")

    return exported_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Convert NVFP4/FP8 double-DequantizeLinear chains to direct float weights. "
            "Pass a single .onnx file, or a directory with llm/, visual/, embedding/ sub-dirs."
        )
    )
    parser.add_argument(
        "model",
        help="An ONNX file or an exported dir with llm/visual/embedding sub-dirs.",
    )
    parser.add_argument(
        "--replace",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Overwrite model.onnx in place (default: True).",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    model = Path(args.model)
    if model.is_dir():
        convert_dir(model, replace=args.replace)
    else:
        model_out = model if args.replace else model.parent / f"{model.stem}_converted.onnx"
        convert_model(model, model_out)


if __name__ == "__main__":
    main()
