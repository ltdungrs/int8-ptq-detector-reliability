# -*- coding: utf-8 -*-
"""Plan §6.7 leakage check, run BEFORE any inference. Exit 2 if any intersection is non-empty."""
import glob, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SP = os.path.join(HERE, "..", "splits")
VAL = r"<DATASETS>\COCO\val2017"


def main():
    val_ids = {int(os.path.splitext(f)[0]) for f in os.listdir(VAL) if f.endswith(".jpg")}
    ptq = set()
    for s in (0, 1, 2):
        ptq |= {int(x) for x in open(os.path.join(SP, f"s_ptq_seed{s}.txt")).read().split()}
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(SP, "s_ptq_sha256.tsv"))]
    ptq_sha = {r[2] for r in rows}
    val_sha = {hashlib.sha256(open(os.path.join(VAL, f), "rb").read()).hexdigest() for f in os.listdir(VAL)}
    out = {"n_val_files": len(val_ids), "n_sptq_union": len(ptq), "n_sptq_sha": len(ptq_sha),
           "sptq_download_errors": sum(r[2].startswith("ERROR") for r in rows),
           "check1_imageid_sptq_x_val": len(ptq & val_ids),
           "check2_sha256_sptq_x_val": len(ptq_sha & val_sha), "check3_splits": {}}
    ok = out["check1_imageid_sptq_x_val"] == 0 and out["check2_sha256_sptq_x_val"] == 0 and out["sptq_download_errors"] == 0
    for p in sorted(glob.glob(os.path.join(SP, "split_*.json"))):
        d = json.load(open(p))
        inter = len(set(d["cal"]) & set(d["test"]))
        out["check3_splits"][os.path.basename(p)] = {"cal": len(d["cal"]), "test": len(d["test"]), "intersection": inter}
        ok &= inter == 0
    out["PASS"] = bool(ok)
    json.dump(out, open(os.path.join(HERE, "..", "leakage_check.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "check3_splits"}))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
