# -*- coding: utf-8 -*-
"""Descriptive (non-decision) outputs, plan §6.6 'Description' + §6.8: metrics/per_config.csv, metrics/paired_deltas.csv,
metrics/descriptive.json (flip rates, FP32-threshold reuse coverage, Bonferroni residual, RQ3(ii) TS n-curve) and figures/*.png.
Reads decision.json + raw npz; never feeds back into the decision. usage: descriptive.py"""
import csv, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import h30_decision as H

ANN = "<DATASETS>/COCO/annotations/instances_val2017.json"
DEC = json.load(open(os.path.join(ROOT, "metrics", "decision.json")))
FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
STATS = ["dDECE", "dDECE_post", "DiD", "DiD_post", "dMPIW", "cov_coord_m", "cov_coord_r", "cov_joint_m", "cov_joint_r", "n_small", "n_large"]


def tables():
    with open(os.path.join(ROOT, "metrics", "per_config.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["det_cfg", "mAP50_95", "dmAP_vs_fp32", "in_E"])
        for k, v in sorted(DEC["map"].items()):
            if k.endswith("_dmap"):
                continue
            w.writerow([k, round(v, 3), round(DEC["map"].get(k + "_dmap", float("nan")), 3) if k + "_dmap" in DEC["map"] else "", k in DEC["E"]])
    with open(os.path.join(ROOT, "metrics", "paired_deltas.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["comparison", "m", "ref", "stat", "point", "ci95_lo", "ci95_hi", "ci90_lo", "ci90_hi", "p_gt0", "split_mean", "split_sd", "sign_count"])
        for name, c in sorted(DEC["comparisons"].items()):
            for s in STATS:
                if s in c:
                    x = c[s]
                    w.writerow([name, c["m"], c["ref"], s, x["point"], *x["ci95"], *x["ci90"], x["p_gt0"], x["split_mean"], x["split_sd"], x["sign_count"]])


def reliability(gt, det, cfgs, split_test):
    plt.figure(figsize=(3.4, 3.2))
    for cfg in cfgs:
        p = os.path.join(ROOT, "raw", det, cfg + ".npz")
        if not os.path.exists(p):
            continue
        m = H.Model(H.load_raw(p), gt)
        conf, tp = [], []
        for iid in split_test:
            d = m.det[iid]; k = (d[1] >= H.CONF_DECE) & m.keep[iid]
            conf.append(d[1][k]); tp.append(m.tp[iid][k])
        conf, tp = np.concatenate(conf), np.concatenate(tp).astype(float)
        b = np.minimum((conf * 10).astype(int), 9)
        n = np.bincount(b, minlength=10); acc = np.bincount(b, tp, 10) / np.maximum(n, 1); mc = np.bincount(b, conf, 10) / np.maximum(n, 1)
        sel = n > 0
        plt.plot(mc[sel], acc[sel], marker="o", ms=3, label=cfg)
    plt.plot([0, 1], [0, 1], "k:", lw=0.8); plt.xlabel("mean confidence"); plt.ylabel("precision (TP rate)")
    plt.title(det, fontsize=9); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(os.path.join(FIG, f"reliability_{det}.png"), dpi=150); plt.close()


def bars(key, fname, ylabel):
    names = [n for n in sorted(DEC["comparisons"]) if "/expl_" not in n]
    plt.figure(figsize=(7, 3))
    pts = [DEC["comparisons"][n][key]["point"] for n in names]
    lo = [DEC["comparisons"][n][key]["ci95"][0] for n in names]; hi = [DEC["comparisons"][n][key]["ci95"][1] for n in names]
    x = np.arange(len(names))
    plt.errorbar(x, pts, yerr=[np.subtract(pts, lo), np.subtract(hi, pts)], fmt="o", ms=3, capsize=2)
    plt.axhline(0, color="k", lw=0.6)
    plt.xticks(x, [n.replace("/", "\n") for n in names], fontsize=6, rotation=90); plt.ylabel(ylabel); plt.tight_layout()
    plt.savefig(os.path.join(FIG, fname), dpi=150); plt.close()


def flips_and_reuse(gt, ids, cal, test):
    out = {}
    for det in [d for d in H.DETS if os.path.isdir(os.path.join(ROOT, "raw", d))]:
        pf = os.path.join(ROOT, "raw", det, "fp32.npz")
        if not os.path.exists(pf):
            continue
        ref = H.Model(H.load_raw(pf), gt)
        for cfg in sorted(os.listdir(os.path.join(ROOT, "raw", det))):
            cfg = cfg[:-4]
            if cfg == "fp32":
                continue
            m = H.Model(H.load_raw(os.path.join(ROOT, "raw", det, cfg + ".npz")), gt)
            c = H.Comparison(m, ref, gt, ids)
            nref = sum(int(((ref.det[i][1] >= H.CONF_DECE) & ref.keep[i]).sum()) for i in test)
            nm = sum(int(((m.det[i][1] >= H.CONF_DECE) & m.keep[i]).sum()) for i in test)
            tpos = np.array([c.pos[i] for i in test]); wt = np.zeros(len(ids)); wt[tpos] = 1
            npair = float(wt[c.P["img"]].sum())
            rec = {"ref_dets_test": nref, "m_dets_test": nm, "pairs_test": npair, "flip_rate_ref_unpaired": 1 - npair / max(nref, 1)}
            G = c.G; wc = np.zeros(len(ids)); wc[[c.pos[i] for i in cal]] = 1
            if len(G["img"]):
                q = np.empty(4)
                for k in range(4):
                    s = np.sort(G["sr"][wc[G["img"]] > 0, k]); n = len(s); kq = int(np.ceil((n + 1) * (1 - H.PER_COORD_ALPHA)))
                    q[k] = s[kq - 1] if kq <= n else np.inf
                t = wt[G["img"]] > 0
                rec["fp32_threshold_reuse_cov_coord"] = float((G["sm"][t] <= q).mean())
                rec["fp32_threshold_reuse_cov_joint"] = float((G["sm"][t] <= q).all(1).mean())
            out[f"{det}/{cfg}"] = rec
    return out


def ts_curve(gt, det, cfg, ids, cal, test):
    m = H.Model(H.load_raw(os.path.join(ROOT, "raw", det, cfg + ".npz")), gt)
    ref = H.Model(H.load_raw(os.path.join(ROOT, "raw", det, "fp32.npz")), gt)
    c = H.Comparison(m, ref, gt, ids)
    wt = np.zeros(len(ids)); wt[[c.pos[i] for i in test]] = 1
    res = {}
    for n in (50, 100, 200, 500, 1000, 2476):
        vals = []
        for r in range(20):
            pick = np.random.default_rng(1000 + r).choice(np.array(sorted(cal)), min(n, len(cal)), replace=False)
            wts = np.zeros(len(ids)); wts[[c.pos[int(i)] for i in pick]] = 1
            vals.append(c.stats(wt, wt, wts)["dDECE_post"])
        res[n] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}
    return res


def main():
    tables()
    gt = H.GT(ANN)
    cal, test = H.split_sets(os.path.join(ROOT, "splits"), H.DEC_SPLIT)
    ids = sorted(set(cal) | set(test))
    for det in [d for d in H.DETS if os.path.isdir(os.path.join(ROOT, "raw", d))]:
        reliability(gt, det, ["fp32", "fp16", "Q1_s0", "Q3_s0", "Q5_s0"], test)
    bars("dDECE", "dDECE_by_config.png", "ΔD-ECE vs FP32 (pp)")
    bars("DiD", "size_DiD_by_config.png", "size DiD (pp)")
    bars("dMPIW", "dMPIW_by_config.png", "ΔMPIW (%)")
    desc = {"flips_and_fp32_threshold_reuse": flips_and_reuse(gt, ids, cal, test)}
    desc["bonferroni_residual_fp32_joint_minus_0.90"] = {n: c["cov_joint_r"]["point"] - 0.90 for n, c in DEC["comparisons"].items() if c["ref"] == "fp32" and "cov_joint_r" in c}
    if os.path.exists(os.path.join(ROOT, "raw", "yolox_s", "Q3_s0.npz")):
        desc["rq3ii_ts_ncurve_yolox_s_Q3_s0"] = ts_curve(gt, "yolox_s", "Q3_s0", ids, cal, test)
    json.dump(desc, open(os.path.join(ROOT, "metrics", "descriptive.json"), "w"), indent=1)
    print("descriptive done")


if __name__ == "__main__":
    main()
