# -*- coding: utf-8 -*-
"""Semantics-preserving rewrite of an ORT QDQ model so TensorRT 10.16 can import it (deviation D6, 2026-11-29).
usage: fix_qdq_for_trt.py <in.onnx> <out.onnx>
No scale, zero point, int8 weight or calibrated range changes. Three edits, each exact:
 1. DequantizeLinear on an INT32 initializer (ORT-quantized Conv/Gemm/InstanceNorm bias) is constant-folded to the FP32 tensor
    the node itself computes, (q - zp) * scale. TRT rejects INT32 DQ ("A DequantizeLayer can only run in INT8/FP8/FP4/INT4").
 2. DequantizeLinear on a 0-d INT8 initializer (RT-DETRv2 decoder scalar constants) is constant-folded to its FP32 value.
    TRT 10.16 aborts on them twice over: importer convertAxis (default axis 1 vs rank 0), and, with axis=0 set (first attempt,
    2026-11-29), the builder: "Quantized constant (...Constant_16_output_0_quantized) is only allowed before DQ or PLUGIN node".
 3. Default-domain opset < 13 with per-channel (axis) Q/DQ is raised to 13, the first opset that defines the axis attribute
    (YOLOX-S official export is opset 11; ORT then rejects the model: "Unrecognized attribute: axis"). Only allowed when every
    op in the graph has the same semantics in opset 11 and 13 (checked against SAFE_11_13)."""
import hashlib, json, sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

SAFE_11_13 = {"Conv", "Sigmoid", "Mul", "Concat", "Add", "MaxPool", "Reshape", "Resize", "SpaceToDepth", "Gather",
              "Transpose", "QuantizeLinear", "DequantizeLinear"}


def main():
    src, dst = sys.argv[1:3]
    m = onnx.load(src)
    g = m.graph
    init = {i.name: i for i in g.initializer}
    rep = {"src": src, "src_sha256": hashlib.sha256(open(src, "rb").read()).hexdigest(), "folded_int32_dq": 0,
           "axis0_set": 0, "opset_from": None}
    keep = []
    for n in g.node:
        if n.op_type == "DequantizeLinear" and n.input[0] in init and init[n.input[0]].data_type == TensorProto.INT32:
            q = numpy_helper.to_array(init[n.input[0]]).astype(np.int64)
            s = numpy_helper.to_array(init[n.input[1]]).astype(np.float32)
            zp = numpy_helper.to_array(init[n.input[2]]).astype(np.int64) if len(n.input) > 2 and n.input[2] else np.zeros_like(s, np.int64)
            ax = next((a.i for a in n.attribute if a.name == "axis"), 1)
            if s.ndim == 1 and s.size > 1:
                shp = [1] * q.ndim; shp[ax] = s.size
                s, zp = s.reshape(shp), zp.reshape(shp)
            val = ((q - zp).astype(np.float32) * s).astype(np.float32)
            g.initializer.append(numpy_helper.from_array(val, n.output[0]))
            rep["folded_int32_dq"] += 1
            continue
        if n.op_type == "DequantizeLinear" and n.input[0] in init and len(init[n.input[0]].dims) == 0:
            q = numpy_helper.to_array(init[n.input[0]]).astype(np.int64)
            s = numpy_helper.to_array(init[n.input[1]]).astype(np.float32)
            zp = numpy_helper.to_array(init[n.input[2]]).astype(np.int64) if len(n.input) > 2 and n.input[2] else 0
            g.initializer.append(numpy_helper.from_array(np.asarray((q - zp) * s, np.float32).reshape(()), n.output[0]))
            rep["folded_0d_dq"] = rep.get("folded_0d_dq", 0) + 1
            continue
        keep.append(n)
    del g.node[:]
    g.node.extend(keep)
    used = {i for n in g.node for i in n.input} | {o.name for o in g.output}
    live = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(live)
    dom = next(o for o in m.opset_import if o.domain in ("", "ai.onnx"))
    has_axis = any(a.name == "axis" for n in g.node if n.op_type in ("QuantizeLinear", "DequantizeLinear") for a in n.attribute)
    if dom.version < 13 and has_axis:
        bad = {n.op_type for n in g.node} - SAFE_11_13
        assert not bad, f"opset bump not proven safe for {bad}"
        rep["opset_from"] = dom.version
        dom.version = 13
        m.ir_version = max(m.ir_version, 7)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    rep.update(dst=dst, dst_sha256=hashlib.sha256(open(dst, "rb").read()).hexdigest())
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
