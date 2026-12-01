# -*- coding: utf-8 -*-
"""D8 helper: A1 mAP (same compute_map as the decision script) for named configs. usage: eval_map_d8.py <det> <cfg> [<cfg>...] -> prints JSON"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h30_decision_d7 as D
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
gt = D.GT("<DATASETS>/COCO/annotations/instances_val2017.json")
det = sys.argv[1]
out = {}
for cfg in sys.argv[2:]:
    raw = D.load_raw(os.path.join(ROOT, "raw", det, cfg + ".npz"))
    mx = max((float(s.max()) for b, s, c in raw.values() if len(s)), default=0.0)
    n25 = sum(int((s >= 0.25).sum()) for b, s, c in raw.values())
    out[cfg] = {"mAP": D.compute_map(gt, raw), "max_score": mx, "n_ge_0.25": n25, "n_images": len(raw)}
print(json.dumps(out))
