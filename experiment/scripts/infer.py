# -*- coding: utf-8 -*-
"""Run one config over an image set, batch 1, fixed ascending image_id order (amendment F8).
usage: infer.py <det> <cfg> <trt|ort> <model_path> <set: val|sptq1_only> [--limit N]
post-NMS -> raw/<det>/<cfg>.npz (repo); pre-NMS -> <DATA_ROOT>/raw_pre/<det>/<cfg>.npz (not committed)."""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h30lib as L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("det"); ap.add_argument("cfg"); ap.add_argument("rt"); ap.add_argument("model"); ap.add_argument("set")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    if a.set == "val":
        imgs = L.image_list("val")
    elif a.set == "sptq1_only":
        s0 = {i for i, _ in L.sptq_list(0)}
        imgs = sorted([(i, p) for i, p in L.sptq_list(1) if i not in s0])
    else:
        raise SystemExit("bad set")
    if a.limit:
        imgs = imgs[:a.limit]
    run = L.TRTRunner(a.model) if a.rt == "trt" else L.ORTRunner(a.model)
    anchors = None
    if a.det == "retinanet_v2":
        z = np.load(os.path.join(L.WORK, "onnx", "retinanet_v2_anchors.npz")); anchors = {k: z[k] for k in z.files}
    w = L.RawWriter()
    t0 = time.time(); tinf = 0.0
    for k, (iid, p) in enumerate(imgs):
        x, meta = L.preprocess(a.det, L.load_bgr(p))
        t1 = time.time(); outs = run(x); tinf += time.time() - t1
        pre, post = L.postprocess(a.det, outs, meta, anchors)
        w.add(iid, pre, post)
        if k % 1000 == 0:
            print(k, round(time.time() - t0, 1), flush=True)
    od = a.outdir or os.path.join(L.ROOT, "raw")
    w.save(os.path.join(od, a.det, f"{a.cfg}.npz"), os.path.join(L.WORK, "raw_pre", a.set, a.det, f"{a.cfg}.npz"))
    info = {"det": a.det, "cfg": a.cfg, "rt": a.rt, "model": a.model, "set": a.set, "n_images": len(imgs),
            "wall_s": round(time.time() - t0, 1), "infer_s": round(tinf, 1), "batch": 1, "order": "ascending image_id"}
    print(json.dumps(info))


if __name__ == "__main__":
    main()
