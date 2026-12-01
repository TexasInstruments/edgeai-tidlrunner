# Copyright (c) 2018-2025, Texas Instruments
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

"""The 16-bit activation tensor list of an ONNX model (TIDL ``output_feature_16bit_names_list``).

As a CLI::

    python tensors_16bit.py model.onnx     # the list, one tensor name per line, nothing else

As a module::

    from tensors_16bit import tensors_16bit
    names = tensors_16bit("model.onnx")    # the same list

The list is the **head closure**: every tensor from the last (weighted) layers' outputs forward to the model
outputs, excluding the graph outputs themselves (e.g. ``output0``)
"""

from __future__ import annotations

import argparse
import sys
from collections import deque

ONNX_WEIGHTED_OPS = {"Conv", "ConvTranspose", "Gemm", "MatMul", "ConvInteger", "MatMulInteger", "QLinearConv",
                     "QLinearMatMul"}
ONNX_METADATA_OPS = {"Shape", "Size"}
ONNX_INDEX_OPS = {"Expand", "Tile", "TopK", "Cast", "QuantizeLinear", "DequantizeLinear"}


def _is_ramp(w) -> bool:
    """True for a constant integer-ramp kernel 0..n-1 (e.g. YOLO's DFL conv)."""
    import numpy as np

    w = np.asarray(w, dtype=np.float64).ravel()
    return 1 < w.size <= 4096 and np.array_equal(w, np.arange(w.size, dtype=np.float64))


def _scope_to_module(node_name: str) -> str:
    """'/model.22/cv2.2/cv2.2.0/conv/Conv' -> 'model.22.cv2.2.0.conv' (torch exporter scope naming: a child scope
    repeats its parent's segment as a prefix, e.g. 'cv2.2' -> 'cv2.2.0', so it replaces it instead of appending)."""
    segs = []
    for p in (x for x in node_name.strip("/").split("/")[:-1] if x):
        if segs and p.startswith(segs[-1] + "."):
            segs[-1] = p
        else:
            segs.append(p)
    return ".".join(segs)


def onnx_boundary(path_or_model) -> dict:
    """Find first / last weighted layers of an ONNX graph.

    Returns dict with ``first``, ``last``, ``fixed`` and ``weighted`` (all weighted nodes) as lists of
    ``{"node", "op", "module"}`` dicts in graph order.
    """
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(path_or_model)) if not isinstance(path_or_model, onnx.ModelProto) else path_or_model
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    const_out = {}  # Constant nodes holding tensors (some exporters store weights this way)
    for n in g.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    const_out[n.output[0]] = a.t
    graph_inputs = {i.name for i in g.input if i.name not in inits}

    def weight_of(n):
        if n.op_type not in ONNX_WEIGHTED_OPS:
            return None, None
        idx = {"QLinearConv": 3, "QLinearMatMul": 3}.get(n.op_type, 1)
        cand = list(n.input[idx: idx + 1]) + ([n.input[0]] if n.op_type in ("MatMul", "Gemm") else [])
        for name in cand:
            if name in inits:
                return name, numpy_helper.to_array(inits[name])
            if name in const_out:
                return name, numpy_helper.to_array(const_out[name])
        return None, None

    weighted, fixed = {}, set()
    for n in g.node:
        wname, w = weight_of(n)
        if w is None:
            continue  # activation x activation MatMul (attention) is not a weighted layer
        key = n.name or n.output[0]
        mod = wname[: -len(".weight")] if wname.endswith(".weight") and not wname.startswith("onnx::") else None
        weighted[key] = {"node": key, "op": n.op_type, "module": mod or (_scope_to_module(n.name) if n.name else None)}
        if _is_ramp(w):
            fixed.add(key)

    producer = {o: n for n in g.node for o in n.output}
    consumers = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    key_of = lambda n: n.name or n.output[0]

    # last: walk backwards from graph outputs, stop at weighted (non-fixed) nodes
    last, seen, q = set(), set(), deque(o.name for o in g.output)
    while q:
        t = q.popleft()
        n = producer.get(t)
        if n is None or key_of(n) in seen:
            continue
        seen.add(key_of(n))
        k = key_of(n)
        if k in weighted and k not in fixed:
            last.add(k)
            continue
        if n.op_type in ONNX_METADATA_OPS:
            continue
        q.extend(i for i in n.input if i and i not in inits)

    # first: walk forwards from graph inputs, stop at weighted (non-fixed) nodes
    first, seen, q = set(), set(), deque(graph_inputs)
    while q:
        t = q.popleft()
        for n in consumers.get(t, []):
            k = key_of(n)
            if k in weighted and k not in fixed:
                first.add(k)
                continue
            if k in seen or n.op_type in ONNX_METADATA_OPS:
                continue
            seen.add(k)
            q.extend(n.output)

    order = [key_of(n) for n in g.node if key_of(n) in weighted]
    pick = lambda s: [weighted[k] for k in order if k in s]  # noqa: E731
    return {"first": pick(first), "last": pick(last), "fixed": pick(fixed), "weighted": pick(set(order))}


def tensors_16bit_layers(path_or_model) -> dict:
    """``{"first", "last", "fixed"}``: lists of ``{"node", "op", "module", "out"}`` dicts in graph order.

    ``out`` is the weighted node's output tensor (the activation edge a runtime quantizes). ``path_or_model``: an
    ``.onnx`` path or a loaded ``onnx.ModelProto``.
    """
    import onnx

    m = onnx.load(str(path_or_model)) if not isinstance(path_or_model, onnx.ModelProto) else path_or_model
    out_of = {n.name or n.output[0]: n.output[0] for n in m.graph.node if n.output}
    b = onnx_boundary(path_or_model)
    return {k: [dict(d, out=out_of.get(d["node"])) for d in b[k]] for k in ("first", "last", "fixed")}


def tensors_16bit(path_or_model) -> list:
    """The 16-bit activation tensor list of an ONNX model, in graph order: every tensor from the last weighted
    layers' outputs forward to the model outputs (graph outputs themselves excluded) — the entries for TIDL's
    ``output_feature_16bit_names_list``. ``path_or_model``: an ``.onnx`` path or a loaded ``onnx.ModelProto``."""
    import onnx

    m = onnx.load(str(path_or_model)) if not isinstance(path_or_model, onnx.ModelProto) else path_or_model
    g = m.graph
    b = tensors_16bit_layers(path_or_model)
    graph_outputs = {o.name for o in g.output}
    consumers = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    inits = {i.name for i in g.initializer}
    inputs = {i.name for i in g.input if i.name not in inits}
    inf = onnx.shape_inference.infer_shapes(m)
    vi = list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)
    dtype = {v.name: v.type.tensor_type.elem_type for v in vi}
    float_t = lambda t: dtype.get(t, onnx.TensorProto.FLOAT) in (  # noqa: E731
        onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.BFLOAT16)
    reach, stack = set(), list(inputs)
    while stack:  # data tensors reachable from the inputs
        t = stack.pop()
        if t in reach:
            continue
        reach.add(t)
        for n in consumers.get(t, []):
            if n.op_type not in ONNX_METADATA_OPS:
                stack.extend(n.output)
    reach = {t for t in reach if float_t(t)}
    data_order = list(inputs) + [o for n in g.node for o in n.output]
    rank = {t: i for i, t in enumerate(data_order)}
    out, seen, stack = [], set(), [d["out"] for d in b["last"]]
    while stack:
        t = stack.pop()
        if t in seen or not t:
            continue
        seen.add(t)
        if t in reach and t not in graph_outputs:
            out.append(t)
        for n in consumers.get(t, []):
            stack.extend(n.output)
    return sorted(set(out), key=lambda t: rank.get(t, 10**9))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="tensors_16bit.py",
                                description="print the 16-bit activation tensor list of an ONNX model "
                                            "(TIDL output_feature_16bit_names_list), one name per line")
    p.add_argument("model", help=".onnx file")
    a = p.parse_args(argv)
    for t in tensors_16bit(a.model):
        print(t)
    return 0


if __name__ == "__main__":
    sys.exit(main())
