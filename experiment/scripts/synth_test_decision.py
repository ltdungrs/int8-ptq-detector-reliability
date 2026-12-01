# -*- coding: utf-8 -*-
"""Synthetic self-test of h30_decision.py (NOT model output). Builds a fake GT + raw npz set where INT8 'Q3' is
over-confident on small objects and FP16 equals FP32 plus tiny noise; expects the script to run end to end.
usage: synth_test_decision.py <outdir>"""
import json, os, subprocess, sys
import numpy as np

out = sys.argv[1]
rng = np.random.default_rng(7)
N = 700
cats = [{"id": i + 1, "name": str(i)} for i in range(80)]
images, anns, aid = [], [], 1
gtb = {}
for i in range(1, N + 1):
    images.append({"id": i, "width": 640, "height": 480, "file_name": f"{i}.jpg"})
    L = []
    for _ in range(rng.integers(1, 6)):
        s = int(rng.choice([20, 60, 150])); x, y = float(rng.uniform(0, 640 - s)), float(rng.uniform(0, 480 - s)); c = int(rng.integers(0, 80))
        anns.append({"id": aid, "image_id": i, "category_id": c + 1, "bbox": [x, y, s, s], "area": s * s, "iscrowd": 0}); aid += 1
        L.append((x, y, s, c))
    gtb[i] = L
os.makedirs(out, exist_ok=True)
ann = os.path.join(out, "gt.json")
json.dump({"images": images, "annotations": anns, "categories": cats}, open(ann, "w"))
sp = os.path.join(out, "splits"); os.makedirs(sp, exist_ok=True)
for s in range(100, 120):
    p = np.random.default_rng(s).permutation(np.arange(1, N + 1)); h = N // 2
    json.dump({"seed": s, "cal": sorted(map(int, p[:h])), "test": sorted(map(int, p[h:]))}, open(os.path.join(sp, f"split_{s}.json"), "w"))


def make(det, cfg, conf_shift_small, noise, seed):
    r = np.random.default_rng(seed)
    ids, n, B, S, C, V = [], [], [], [], [], []
    for i in range(1, N + 1):
        bl, sl, cl = [], [], []
        for (x, y, s, c) in gtb[i]:
            j = r.normal(0, 0.05 * s, 4)
            base = 0.55 + 0.3 * (s > 50)
            conf = np.clip(base + (conf_shift_small if s < 32 else 0) + r.normal(0, noise), 0.11, 0.99)
            bl.append([x + j[0], y + j[1], x + s + j[2], y + s + j[3]]); sl.append(conf); cl.append(c)
        for _ in range(2):
            x, y = r.uniform(0, 600), r.uniform(0, 440)
            bl.append([x, y, x + 30, y + 30]); sl.append(r.uniform(0.1, 0.5) + (conf_shift_small / 2)); cl.append(int(r.integers(0, 80)))
        ids.append(i); n.append(len(sl)); B += bl; S += list(np.clip(sl, 0.0, 0.999)); C += cl; V.append(np.zeros((len(sl), 80)))
    d = os.path.join(out, "raw", det); os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, cfg + ".npz"), image_id=np.array(ids), n=np.array(n), boxes=np.array(B, np.float32),
                        scores=np.array(S, np.float32), labels=np.array(C, np.int16), probs80=np.concatenate(V).astype(np.float16))


for det in ("yolox_s", "rtdetrv2_r18"):
    make(det, "fp32", 0.0, 0.02, 1)
    make(det, "fp16", 0.0, 0.02, 1)
    for k, q in enumerate(["Q1_s0", "Q2_s0", "Q3_s0", "Q4_s0", "Q5_s0"]):
        make(det, q, 0.25 if q != "Q4_s0" else 0.0, 0.02, 1)
    make(det, "Q3_s0_rebuild", 0.25, 0.02, 2)
    make(det, "ort_Q3_s0", 0.25, 0.02, 3)
    make(det, "headfp16_Q3_s0", 0.1, 0.02, 1)
here = os.path.dirname(os.path.abspath(__file__))
r = subprocess.run([sys.executable, os.path.join(here, "h30_decision.py"), "--raw", os.path.join(out, "raw"), "--ann", ann, "--splits", sp,
                    "--out", os.path.join(out, "decision_synth.json"), "--smoke-B", "40"], capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-3000:])
sys.exit(r.returncode)
