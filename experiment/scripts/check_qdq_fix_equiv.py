# -*- coding: utf-8 -*-
"""Deviation D6 evidence: ORT-CPU outputs of each original QDQ model vs its fix_qdq_for_trt.py rewrite, on the first 2 S_PTQ
seed-0 images, graph optimisations off. YOLOX-S originals are opset 11 and do not load in ORT ("Unrecognized attribute: axis"),
so their reference is the original graph with only the opset field set to 13 (this isolates edits 1-2).
usage: check_qdq_fix_equiv.py <det_tag> ...   -> one JSON line per model"""
import hashlib, json, os, sys
import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h30lib as L


def sess(m):
    so = ort.SessionOptions(); so.intra_op_num_threads = 2
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(m if isinstance(m, str) else m.SerializeToString(), so, providers=["CPUExecutionProvider"])


def main():
    for dt in sys.argv[1:]:
        det = next(d for d in ("yolox_s", "rtdetrv2_r18", "retinanet_v2") if dt.startswith(d))
        a = os.path.join(L.WORK, "onnx", dt + ".onnx"); b = os.path.join(L.WORK, "onnx_fix", dt + ".onnx")
        ref = "original"
        if det == "yolox_s":
            m = onnx.load(a); next(o for o in m.opset_import if o.domain in ("", "ai.onnx")).version = 13; m.ir_version = max(m.ir_version, 7)
            A = sess(m); ref = "original with opset field 13"
        else:
            A = sess(a)
        B = sess(b)
        x = np.concatenate([L.preprocess(det, L.load_bgr(p))[0] for _, p in L.sptq_list(0)[:2]])
        name = A.get_inputs()[0].name; mx = 0.0
        for k in range(2):
            f = {name: np.ascontiguousarray(x[k:k + 1])}
            for u, v in zip(A.run(None, f), B.run(None, f)):
                mx = max(mx, float(np.max(np.abs(u.astype(np.float64) - v.astype(np.float64)))))
        print(json.dumps({"model": dt, "reference": ref, "n_images": 2, "max_abs_diff": mx,
                          "fix_sha256": hashlib.sha256(open(b, "rb").read()).hexdigest()}), flush=True)


if __name__ == "__main__":
    main()
