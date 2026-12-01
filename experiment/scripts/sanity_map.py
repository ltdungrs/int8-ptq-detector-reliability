# -*- coding: utf-8 -*-
"""Feasibility-only mAP on the train2017 S_PTQ seed-1-only images (NOT val, NOT a pilot metric).
usage: sanity_map.py <npz> [<npz> ...]"""
import io, contextlib, json, os, sys
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h30lib as L


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(os.path.join(L.ANN, "instances_train2017.json"))
    for path in sys.argv[1:]:
        z = np.load(path)
        res, off = [], 0
        for iid, n in zip(z["image_id"], z["n"]):
            for b, s, c in zip(z["boxes"][off:off + n], z["scores"][off:off + n], z["labels"][off:off + n]):
                res.append({"image_id": int(iid), "category_id": L.COCO_IDS[int(c)],
                            "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])], "score": float(s)})
            off += n
        with contextlib.redirect_stdout(io.StringIO()):
            dt = gt.loadRes(res)
            E = COCOeval(gt, dt, "bbox"); E.params.imgIds = [int(i) for i in z["image_id"]]
            E.evaluate(); E.accumulate(); E.summarize()
        print(json.dumps({"npz": path, "n_img": len(z["image_id"]), "mAP50_95": round(E.stats[0], 4), "mAP50": round(E.stats[1], 4)}))


if __name__ == "__main__":
    main()
