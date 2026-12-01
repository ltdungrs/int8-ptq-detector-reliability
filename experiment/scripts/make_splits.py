# -*- coding: utf-8 -*-
"""Plan §6.7: S_PTQ (512 train2017 imgs x seeds 0,1,2) and S_CAL/S_TEST (20 splits, seeds 100-119) over val2017 imgs with >=1 non-crowd instance."""
import json, os, sys
import numpy as np

ANN = r"<DATASETS>\COCO\annotations"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "splits")


def main():
    val = json.load(open(os.path.join(ANN, "instances_val2017.json"), encoding="utf-8"))
    ids = sorted({a["image_id"] for a in val["annotations"] if not a["iscrowd"]})
    print("val2017 images with >=1 non-crowd instance:", len(ids))
    for s in range(100, 120):
        rng = np.random.default_rng(s)
        perm = rng.permutation(np.array(ids))
        h = len(ids) // 2
        json.dump({"seed": s, "cal": sorted(map(int, perm[:h])), "test": sorted(map(int, perm[h:]))},
                  open(os.path.join(OUT, f"split_{s}.json"), "w"))
    tr = json.load(open(os.path.join(ANN, "instances_train2017.json"), encoding="utf-8"))
    tids = np.array(sorted(im["id"] for im in tr["images"]))
    url = {im["id"]: (im["file_name"], im["coco_url"]) for im in tr["images"]}
    union = set()
    for s in (0, 1, 2):
        pick = sorted(map(int, np.random.default_rng(s).choice(tids, 512, replace=False)))
        union |= set(pick)
        open(os.path.join(OUT, f"s_ptq_seed{s}.txt"), "w").write("\n".join(map(str, pick)) + "\n")
    with open(os.path.join(OUT, "s_ptq_urls.tsv"), "w") as f:
        for i in sorted(union):
            f.write(f"{i}\t{url[i][0]}\t{url[i][1]}\n")
    print("S_PTQ union images:", len(union))


if __name__ == "__main__":
    sys.exit(main())
