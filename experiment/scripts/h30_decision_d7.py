# -*- coding: utf-8 -*-
"""H30 pilot decision script. Implements H30-PILOT-DECISION-SPEC v1 (plan_H30_round2.md §6 AMENDMENT A1, A1.3).
SPEC_SHA256 = 617c68119c5ad7b8c72157d15bc4440e7da0f03a8639b4bfc296874cc51fdca9
usage: h30_decision.py --raw <raw dir> --ann <instances_val2017.json> --splits <splits dir> --out <decision.json>
       [--tech-flags <json>] [--smoke-B N  (synthetic self-test only; decision runs use boot_B=2000)]
Implementation choices where the spec is silent are listed in IMPLEMENTATION_NOTES and copied into decision.json."""
import argparse, contextlib, hashlib, io, json, math, os, sys, time
import numpy as np
from scipy.optimize import linear_sum_assignment

SPEC_SHA256 = "617c68119c5ad7b8c72157d15bc4440e7da0f03a8639b4bfc296874cc51fdca9"
ALPHA_CP = 0.10; PER_COORD_ALPHA = ALPHA_CP / 4; IOU_TP = 0.50; CONF_DECE = 0.10; CONF_CP = 0.25; BINS = 10
ACC_MAX = 1.0; THR_DECE = 1.0; LB_DECE = 0.5; THR_MPIW = 15.8; LB_MPIW = 7.9; TS_BAND = 0.5; MIN_SIZE = 300
BOOT_B = 2000; BOOT_SEED = 20261124; HOLM_ALPHA = 0.05; SPLITS = list(range(100, 120)); DEC_SPLIT = 100
SIGN_MIN = 16; TS_N = 200; TS_GRID = np.exp(np.linspace(np.log(0.25), np.log(4.0), 200))
FLOOR = {"dDECE": 0.5, "dMPIW": 2.0}; THR = {"dDECE": THR_DECE, "dMPIW": THR_MPIW}
DETS = ["yolox_s", "rtdetrv2_r18", "retinanet_v2", "yolox_tiny"]; QS = ["Q1", "Q2", "Q3", "Q4", "Q5"]
IMPLEMENTATION_NOTES = [
    "GT matching for G (MPIW) is class-agnostic Hungarian on IoU (spec S1 names no class constraint); P and TP labelling are same-class as specified.",
    "A detection removed by the crowd rule (S1) is excluded from P pairs and from TS fitting.",
    "Point-estimate TS images: default_rng(200+split).choice(sorted S_CAL, 200, replace=False). In bootstrap replicate r the TS images are 200 draws with replacement from the resampled S_CAL (equivalently from S_CAL).",
    "MPIW = mean over S_TEST G-instances of the mean over 4 box coordinates of 2*q_hat_c*scale_c (scale = predicted box w for x1,x2 and h for y1,y2). If ceil((n+1)(1-a))>n, q_hat=inf.",
    "F5(i) p-value: one-sided bootstrap p that the statistic is NOT beyond the band on the side of the point estimate: (1+#{rep<=+0.5})/(B+1) if point>0 else (1+#{rep>=-0.5})/(B+1).",
    "Exploratory (a) stat = dDECE(Q1 vs FP32) - dDECE(Q3 vs FP32); (b) stat = dDECE(Q3) - dDECE(headFP16 Q3), share = stat/dDECE(Q3); (d) dDECE(Q3 rebuild vs Q3 build1); (e) dDECE(ORT-CPU Q3 vs TRT Q3). Exploratory p are two-sided bootstrap p = min(1, 2*min(p>0, p<0)).",
    "dDECE for a size group uses the D-ECE of the pairs in that group only.",
    "Sign rule compares the sign of each split's point estimate with the decision-split point estimate (zero counts as no match).",
    "S8 is applied in its listed order (registered 2026-11-28 before any real model output): GO_STRONG, else GO_WEAK if any of H-P1/H-P2/F5, else NO_GO if the S7 condition holds, else INCONCLUSIVE. The S7 NO_GO flag is always reported even when a GO label wins.",
]


def holm(ps):
    ps = list(ps); m = len(ps)
    if m == 0:
        return []
    order = np.argsort(ps); adj = [0.0] * m; run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj


def iou_mat(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-12)


def hungarian(iou, valid):
    if iou.size == 0:
        return []
    cost = np.where(valid, -iou, 1e6)
    r, c = linear_sum_assignment(cost)
    return [(i, j) for i, j in zip(r, c) if valid[i, j]]


class GT:
    def __init__(self, ann_path):
        d = json.load(open(ann_path))
        cats = sorted(c["id"] for c in d["categories"])
        self.cat_index = {c: k for k, c in enumerate(cats)}
        self.img = {}
        for im in d["images"]:
            self.img[im["id"]] = {"b": [], "c": [], "crowd": []}
        for a in d["annotations"]:
            x, y, w, h = a["bbox"]
            r = self.img[a["image_id"]]
            r["b"].append([x, y, x + w, y + h]); r["c"].append(self.cat_index[a["category_id"]]); r["crowd"].append(a["iscrowd"])
        for r in self.img.values():
            r["b"] = np.array(r["b"], np.float64).reshape(-1, 4); r["c"] = np.array(r["c"], np.int64); r["crowd"] = np.array(r["crowd"], bool)
        self.path, self.raw = ann_path, d


def load_raw(path):
    z = np.load(path)
    off = np.concatenate([[0], np.cumsum(z["n"])])
    out = {}
    for k, iid in enumerate(z["image_id"]):
        s, e = off[k], off[k + 1]
        out[int(iid)] = (z["boxes"][s:e].astype(np.float64), z["scores"][s:e].astype(np.float64), z["labels"][s:e].astype(np.int64))
    return out


def tp_label(det, g):
    """S1 TP labelling: returns (keep_mask, tp) for detections with conf>=CONF_DECE (in original order)."""
    b, s, c = det
    sel = np.nonzero(s >= CONF_DECE)[0]
    keep = np.zeros(len(s), bool); tp = np.zeros(len(s), bool)
    order = sel[np.argsort(-s[sel], kind="stable")]
    nc = ~g["crowd"]; used = np.zeros(len(g["c"]), bool)
    ious = iou_mat(b[order], g["b"]) if len(order) else np.zeros((0, len(g["c"])))
    for k, i in enumerate(order):
        best, bj = -1.0, -1
        for j in range(len(g["c"])):
            if nc[j] and not used[j] and g["c"][j] == c[i] and ious[k, j] >= IOU_TP and ious[k, j] > best:
                best, bj = ious[k, j], j
        if bj >= 0:
            used[bj] = True; keep[i] = True; tp[i] = True
            continue
        crowd_hit = any(g["crowd"][j] and g["c"][j] == c[i] and ious[k, j] >= IOU_TP for j in range(len(g["c"])))
        keep[i] = not crowd_hit
    return keep, tp


class Model:
    def __init__(self, raw, gt):
        self.det, self.keep, self.tp = raw, {}, {}
        for iid, d in raw.items():
            self.keep[iid], self.tp[iid] = tp_label(d, gt.img[iid])


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Comparison:
    """Per-image precomputation for one (m, ref) pair; all statistics are evaluated from image weights."""

    def __init__(self, m, ref, gt, img_ids):
        self.ids = list(img_ids); self.pos = {iid: k for k, iid in enumerate(self.ids)}
        P = {k: [] for k in ("img", "cm", "tm", "cr", "tr", "size")}
        G = {k: [] for k in ("img", "sm", "sr", "wm", "wr")}
        TS = {"m": {"img": [], "lg": [], "tp": []}, "r": {"img": [], "lg": [], "tp": []}}
        for k, iid in enumerate(self.ids):
            g = gt.img[iid]
            dm, dr = m.det[iid], ref.det[iid]
            for key, mod, d in (("m", m, dm), ("r", ref, dr)):
                sel = np.nonzero((d[1] >= CONF_DECE) & mod.keep[iid])[0]
                TS[key]["img"].append(np.full(len(sel), k)); TS[key]["lg"].append(logit(d[1][sel])); TS[key]["tp"].append(mod.tp[iid][sel].astype(float))
            im = np.nonzero((dm[1] >= CONF_DECE) & m.keep[iid])[0]; ir = np.nonzero((dr[1] >= CONF_DECE) & ref.keep[iid])[0]
            if len(im) and len(ir):
                iou = iou_mat(dm[0][im], dr[0][ir]); valid = (iou >= IOU_TP) & (dm[2][im][:, None] == dr[2][ir][None, :])
                for a, b in hungarian(iou, valid):
                    i, j = im[a], ir[b]
                    rb = dr[0][j]; area = (rb[2] - rb[0]) * (rb[3] - rb[1])
                    P["img"].append(k); P["cm"].append(dm[1][i]); P["tm"].append(float(m.tp[iid][i]))
                    P["cr"].append(dr[1][j]); P["tr"].append(float(ref.tp[iid][j]))
                    P["size"].append(0 if area < 32 ** 2 else (2 if area > 96 ** 2 else 1))
            nc = np.nonzero(~g["crowd"])[0]
            if len(nc):
                mm = self._gtmatch(dm, g["b"][nc]); mr = self._gtmatch(dr, g["b"][nc])
                for gi in set(mm) & set(mr):
                    y = g["b"][nc][gi]
                    for key, mt, d in (("m", mm, dm), ("r", mr, dr)):
                        bx = d[0][mt[gi]]; w = max(bx[2] - bx[0], 1e-6); h = max(bx[3] - bx[1], 1e-6)
                        sc = np.abs(y - bx) / np.array([w, h, w, h])
                        G["s" + key].append(sc); G["w" + key].append(np.array([w, h, w, h]))
                    G["img"].append(k)
        self.P = {k: np.array(v, float) for k, v in P.items()}; self.P["img"] = self.P["img"].astype(int); self.P["size"] = self.P["size"].astype(int)
        self.G = {"img": np.array(G["img"], int)}
        for k in ("sm", "sr", "wm", "wr"):
            self.G[k] = np.array(G[k], float).reshape(-1, 4)
        self.TS = {}
        for key in ("m", "r"):
            img = np.concatenate(TS[key]["img"]).astype(int); lg = np.concatenate(TS[key]["lg"]); tp = np.concatenate(TS[key]["tp"])
            p = 1 / (1 + np.exp(-lg[:, None] / TS_GRID[None, :])); p = np.clip(p, 1e-12, 1 - 1e-12)
            loss = -(tp[:, None] * np.log(p) + (1 - tp[:, None]) * np.log(1 - p))
            self.TS[key] = (img, loss)
        self.P["lm"] = logit(self.P["cm"]) if len(self.P["cm"]) else np.zeros(0)
        self.P["lr"] = logit(self.P["cr"]) if len(self.P["cr"]) else np.zeros(0)

    @staticmethod
    def _gtmatch(d, gb):
        sel = np.nonzero(d[1] >= CONF_CP)[0]
        if len(sel) == 0:
            return {}
        iou = iou_mat(gb, d[0][sel])
        return {a: sel[b] for a, b in hungarian(iou, iou >= IOU_TP)}

    @staticmethod
    def dece(conf, tp, w):
        n = w.sum()
        if n <= 0:
            return float("nan")
        bi = np.minimum((conf * BINS).astype(int), BINS - 1)
        return float(np.abs(np.bincount(bi, w * (tp - conf), BINS)).sum() / n) * 100.0

    def fit_T(self, key, wimg):
        img, loss = self.TS[key]
        if len(img) == 0:
            return 1.0
        return float(TS_GRID[np.argmin(wimg[img] @ loss)])

    def stats(self, wtest, wcal, wts):
        """All statistics for given per-image weights (test, cal, TS-fit)."""
        P, out = self.P, {}
        wp = wtest[P["img"]] if len(P["img"]) else np.zeros(0)
        out["dDECE"] = self.dece(P["cm"], P["tm"], wp) - self.dece(P["cr"], P["tr"], wp) if len(wp) else float("nan")
        Tm, Tr = self.fit_T("m", wts), self.fit_T("r", wts)
        cm2 = 1 / (1 + np.exp(-P["lm"] / Tm)); cr2 = 1 / (1 + np.exp(-P["lr"] / Tr))
        out["dDECE_post"] = self.dece(cm2, P["tm"], wp) - self.dece(cr2, P["tr"], wp) if len(wp) else float("nan")
        for tag, a, b in (("", P["cm"], P["cr"]), ("_post", cm2, cr2)):
            g = {}
            for s in (0, 2):
                msk = P["size"] == s
                g[s] = self.dece(a[msk], P["tm"][msk], wp[msk]) - self.dece(b[msk], P["tr"][msk], wp[msk]) if msk.any() else float("nan")
            out["DiD" + tag] = g[0] - g[2]
        out["n_small"] = float(wp[P["size"] == 0].sum()) if len(wp) else 0.0
        out["n_large"] = float(wp[P["size"] == 2].sum()) if len(wp) else 0.0
        out["T_m"], out["T_r"] = Tm, Tr
        Gd = self.G
        if len(Gd["img"]):
            wc, wt = wcal[Gd["img"]], wtest[Gd["img"]]
            mp = {}
            for key in ("m", "r"):
                q = np.empty(4)
                for c in range(4):
                    s = Gd["s" + key][:, c]; msk = wc > 0
                    ss, ww = s[msk], wc[msk]; o = np.argsort(ss); ss, ww = ss[o], ww[o]
                    n = ww.sum(); kq = math.ceil((n + 1) * (1 - PER_COORD_ALPHA))
                    q[c] = np.inf if (n == 0 or kq > n) else ss[np.searchsorted(np.cumsum(ww), kq)]
                width = (2 * q[None, :] * Gd["w" + key]).mean(1)
                nt = wt.sum()
                mp[key] = float((wt * width).sum() / nt) if nt > 0 else float("nan")
                out["cov_coord_" + key] = float((wt[:, None] * (Gd["s" + key] <= q[None, :])).sum() / (4 * nt)) if nt > 0 else float("nan")
                out["cov_joint_" + key] = float((wt * (Gd["s" + key] <= q[None, :]).all(1)).sum() / nt) if nt > 0 else float("nan")
            out["dMPIW"] = 100.0 * (mp["m"] / mp["r"] - 1) if mp["r"] > 0 and np.isfinite(mp["r"]) else float("nan")
            out["MPIW_m"], out["MPIW_r"] = mp["m"], mp["r"]
        else:
            out["dMPIW"] = float("nan")
            for key in ("m", "r"):
                out["cov_coord_" + key] = float("nan"); out["cov_joint_" + key] = float("nan")
        return out


def split_sets(splits_dir, s):
    d = json.load(open(os.path.join(splits_dir, f"split_{s}.json")))
    return d["cal"], d["test"]


class Evaluator:
    def __init__(self, comp, splits_dir, B):
        self.c, self.B = comp, B
        n = len(comp.ids)
        self.split_point = {}
        for s in SPLITS:
            cal, test = split_sets(splits_dir, s)
            wt = self._w(test); wc = self._w(cal)
            ts_imgs = np.random.default_rng(200 + s).choice(np.array(sorted(cal)), TS_N, replace=False)
            self.split_point[s] = comp.stats(wt, wc, self._w(ts_imgs))
        cal, test = split_sets(splits_dir, DEC_SPLIT)
        ci = np.array([comp.pos[i] for i in cal]); ti = np.array([comp.pos[i] for i in test])
        rng = np.random.default_rng(BOOT_SEED)
        self.reps = []
        for _ in range(B):
            rc = rng.choice(ci, len(ci), replace=True); rt = rng.choice(ti, len(ti), replace=True)
            rts = rc[rng.choice(len(rc), TS_N, replace=True)]
            self.reps.append(comp.stats(np.bincount(rt, minlength=n).astype(float), np.bincount(rc, minlength=n).astype(float),
                                        np.bincount(rts, minlength=n).astype(float)))

    def _w(self, ids):
        w = np.zeros(len(self.c.ids))
        for i in ids:
            w[self.c.pos[int(i)]] += 1
        return w

    def summary(self, k):
        pt = self.split_point[DEC_SPLIT][k]
        r = np.array([x[k] for x in self.reps], float); r = r[np.isfinite(r)]
        per = [self.split_point[s][k] for s in SPLITS]
        sign = int(sum(1 for v in per if np.isfinite(v) and np.sign(v) == np.sign(pt) and v != 0)) if np.isfinite(pt) else 0
        res = {"point": pt, "n_rep_finite": int(len(r)), "split_mean": float(np.nanmean(per)), "split_sd": float(np.nanstd(per, ddof=1)),
               "sign_count": sign}
        if len(r):
            res.update({"ci95": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))],
                        "ci90": [float(np.percentile(r, 5)), float(np.percentile(r, 95))],
                        "p_gt0": float((1 + (r <= 0).sum()) / (len(r) + 1)), "p_lt0": float((1 + (r >= 0).sum()) / (len(r) + 1)),
                        "p_out_band": float((1 + ((r <= TS_BAND) if pt > 0 else (r >= -TS_BAND)).sum()) / (len(r) + 1))})
        else:
            res.update({"ci95": [float("nan")] * 2, "ci90": [float("nan")] * 2, "p_gt0": 1.0, "p_lt0": 1.0, "p_out_band": 1.0})
        return res


def passes(s, thr, lb, p_adj):
    return bool(np.isfinite(s["point"]) and s["point"] >= thr and s["ci95"][0] >= lb and s["sign_count"] >= SIGN_MIN and p_adj <= HOLM_ALPHA)


def compute_map(gt, raw):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    cats = sorted(gt.cat_index, key=lambda c: gt.cat_index[c])
    res = []
    for iid, (b, s, c) in raw.items():
        for bb, ss, cc in zip(b, s, c):
            res.append({"image_id": iid, "category_id": cats[int(cc)], "bbox": [bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1]], "score": float(ss)})
    with contextlib.redirect_stdout(io.StringIO()):
        C = COCO(); C.dataset = gt.raw; C.createIndex()
        if not res:
            return 0.0
        E = COCOeval(C, C.loadRes(res), "bbox"); E.params.imgIds = sorted(raw); E.evaluate(); E.accumulate(); E.summarize()
    return float(E.stats[0]) * 100.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--ann", required=True); ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--tech-flags", default=None); ap.add_argument("--smoke-B", type=int, default=0)
    a = ap.parse_args()
    B = a.smoke_B or BOOT_B
    t0 = time.time()
    gt = GT(a.ann)
    ids = set()
    for s in SPLITS:
        c, t = split_sets(a.splits, s); ids |= set(c) | set(t)
    ids = sorted(ids)
    tech = json.load(open(a.tech_flags)) if a.tech_flags else {}
    D = {"spec_sha256": SPEC_SHA256, "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(), "boot_B": B,
         "smoke_test": bool(a.smoke_B), "implementation_notes": IMPLEMENTATION_NOTES, "technical_kill_flags": tech,
         "map": {}, "E": [], "comparisons": {}}
    models, maps = {}, {}

    def model(det, cfg):
        key = (det, cfg)
        if key not in models:
            p = os.path.join(a.raw, det, cfg + ".npz")
            if not os.path.exists(p):
                models[key] = None
            else:
                raw = load_raw(p); models[key] = Model(raw, gt); maps[key] = compute_map(gt, raw)
                D["map"][f"{det}/{cfg}"] = maps[key]
        return models[key]

    def evaluate(name, det, m_cfg, r_cfg):
        m, r = model(det, m_cfg), model(det, r_cfg)
        if m is None or r is None:
            return None
        ev = Evaluator(Comparison(m, r, gt, ids), a.splits, B)
        keys = ["dDECE", "dDECE_post", "DiD", "DiD_post", "dMPIW", "n_small", "n_large", "cov_coord_m", "cov_coord_r", "cov_joint_m", "cov_joint_r"]
        D["comparisons"][name] = {"det": det, "m": m_cfg, "ref": r_cfg, **{k: ev.summary(k) for k in keys}}
        return D["comparisons"][name]

    dets = [d for d in DETS if os.path.isdir(os.path.join(a.raw, d))]
    for det in dets:
        if model(det, "fp32") is None:
            continue
        for q in QS:
            cfg = f"{q}_s0"
            if model(det, cfg) is None:
                continue
            dmap = maps[(det, cfg)] - maps[(det, "fp32")]
            D["map"][f"{det}/{cfg}_dmap"] = dmap
            evaluate(f"{det}/{cfg}", det, cfg, "fp32")
            if abs(dmap) <= ACC_MAX:
                D["E"].append(f"{det}/{cfg}")
        evaluate(f"{det}/fp16", det, "fp16", "fp32")
    C = D["comparisons"]
    E = D["E"]
    # S5 void flags (FP16, no Holm)
    void = {}
    for det in dets:
        f = C.get(f"{det}/fp16")
        v = {}
        if f:
            v["H-P1"] = passes(f["dDECE"], THR_DECE, LB_DECE, f["dDECE"]["p_gt0"])
            ev2 = f["n_small"]["point"] >= MIN_SIZE and f["n_large"]["point"] >= MIN_SIZE
            v["H-P2"] = bool(ev2 and passes(f["DiD"], THR_DECE, LB_DECE, f["DiD"]["p_gt0"]))
            s = f["dDECE_post"]
            v["F5i"] = bool(np.isfinite(s["point"]) and (s["ci95"][0] > TS_BAND or s["ci95"][1] < -TS_BAND) and s["p_out_band"] <= HOLM_ALPHA)
            v["F5ii"] = bool(ev2 and passes(f["DiD_post"], THR_DECE, LB_DECE, f["DiD_post"]["p_gt0"]))
            v["F5iii"] = passes(f["dMPIW"], THR_MPIW, LB_MPIW, f["dMPIW"]["p_gt0"])
        void[det] = v
    D["void"] = void
    isvoid = lambda det, crit: bool(void.get(det, {}).get(crit, False))
    # H-P1
    hp1 = {}
    adj = holm([C[n]["dDECE"]["p_gt0"] for n in E])
    for n, pa in zip(E, adj):
        det = C[n]["det"]
        hp1[n] = {"p_raw": C[n]["dDECE"]["p_gt0"], "p_holm": pa, "pass_stat": passes(C[n]["dDECE"], THR_DECE, LB_DECE, pa), "void": isvoid(det, "H-P1")}
        hp1[n]["pass"] = hp1[n]["pass_stat"] and not hp1[n]["void"]
    ok = [n for n in E if hp1[n]["pass"]]
    D["H-P1"] = {"configs": hp1, "passing": ok, "TRUE": bool(len(ok) >= 3 and len({C[n]["det"] for n in ok}) >= 2)}
    # H-P2
    hp2, evl = {}, []
    for det in dets:
        n = f"{det}/Q3_s0"
        e = n in E and C[n]["n_small"]["point"] >= MIN_SIZE and C[n]["n_large"]["point"] >= MIN_SIZE
        hp2[det] = {"evaluable": bool(e)}
        if e:
            evl.append(det)
    adj = holm([C[f"{d}/Q3_s0"]["DiD"]["p_gt0"] for d in evl])
    adj2 = holm([C[f"{d}/Q3_s0"]["DiD_post"]["p_gt0"] for d in evl])
    for d, pa, pb in zip(evl, adj, adj2):
        s = C[f"{d}/Q3_s0"]
        hp2[d].update({"p_raw": s["DiD"]["p_gt0"], "p_holm": pa, "pass_stat": passes(s["DiD"], THR_DECE, LB_DECE, pa), "void": isvoid(d, "H-P2"),
                       "F5ii_p_raw": s["DiD_post"]["p_gt0"], "F5ii_p_holm": pb, "F5ii_pass_stat": passes(s["DiD_post"], THR_DECE, LB_DECE, pb),
                       "F5ii_void": isvoid(d, "F5ii")})
        hp2[d]["pass"] = hp2[d]["pass_stat"] and not hp2[d]["void"]
        hp2[d]["F5ii_pass"] = hp2[d]["F5ii_pass_stat"] and not hp2[d]["F5ii_void"]
    D["H-P2"] = {"detectors": hp2, "TRUE": any(hp2[d].get("pass", False) for d in dets)}
    # F5
    f5i, f5iii = {}, {}
    adj_i = holm([C[n]["dDECE_post"]["p_out_band"] for n in E]); adj_iii = holm([C[n]["dMPIW"]["p_gt0"] for n in E])
    for n, pi, piii in zip(E, adj_i, adj_iii):
        det, s = C[n]["det"], C[n]["dDECE_post"]
        out = bool(np.isfinite(s["point"]) and (s["ci95"][0] > TS_BAND or s["ci95"][1] < -TS_BAND))
        f5i[n] = {"p_raw": s["p_out_band"], "p_holm": pi, "pass": bool(out and pi <= HOLM_ALPHA and not isvoid(det, "F5i")), "void": isvoid(det, "F5i")}
        f5iii[n] = {"p_raw": C[n]["dMPIW"]["p_gt0"], "p_holm": piii, "pass": passes(C[n]["dMPIW"], THR_MPIW, LB_MPIW, piii) and not isvoid(det, "F5iii"),
                    "void": isvoid(det, "F5iii")}
    f5ii = {d: hp2[d].get("F5ii_pass", False) for d in dets}
    D["F5"] = {"i": f5i, "ii": f5ii, "iii": f5iii,
               "TRUE": bool(any(v["pass"] for v in f5i.values()) or any(f5ii.values()) or any(v["pass"] for v in f5iii.values()))}
    # S7 TOST
    delta, noisy, equiv = {}, {}, {}
    for det in dets:
        f = C.get(f"{det}/fp16")
        for k in ("dDECE", "dMPIW"):
            if not f:
                continue
            dk = max(FLOOR[k], abs(f[k]["point"]) + 2 * f[k]["split_sd"]) if np.isfinite(f[k]["point"]) else float("inf")
            delta[f"{det}/{k}"] = dk; noisy[f"{det}/{k}"] = bool(dk > THR[k])
    for n in E:
        det = C[n]["det"]
        equiv[n] = {k: bool(f"{det}/{k}" in delta and np.isfinite(C[n][k]["ci90"][0]) and C[n][k]["ci90"][0] >= -delta[f"{det}/{k}"]
                            and C[n][k]["ci90"][1] <= delta[f"{det}/{k}"]) for k in ("dDECE", "dMPIW")}
    dets_in_E = {C[n]["det"] for n in E}
    used_noisy = any(noisy.get(f"{C[n]['det']}/{k}", True) for n in E for k in ("dDECE", "dMPIW"))
    nogo = bool((not D["H-P1"]["TRUE"]) and len(dets_in_E) >= 2 and all(all(v.values()) for v in equiv.values()) and not used_noisy)
    D["TOST"] = {"delta": delta, "too_noisy": noisy, "equivalent": equiv, "NO_GO": nogo}
    # exploratory
    expl = {}
    for det in dets:
        pairs = [("a_Q1_vs_Q3", "Q1_s0", "Q3_s0", "fp32", "diff"), ("b_headfp16", "Q3_s0", "headfp16_Q3_s0", "fp32", "diff"),
                 ("d_rebuild", "Q3_s0_rebuild", "Q3_s0", None, "direct"), ("e_ort_vs_trt", "ort_Q3_s0", "Q3_s0", None, "direct")]
        for nm, c1, c2, ref, kind in pairs:
            if kind == "direct":
                r = evaluate(f"{det}/expl_{nm}", det, c1, c2)
                if r:
                    s = r["dDECE"]; expl[f"{det}/{nm}"] = {"point": s["point"], "ci95": s["ci95"], "p": min(1.0, 2 * min(s["p_gt0"], s["p_lt0"]))}
            else:
                if model(det, c1) is None or model(det, c2) is None:
                    continue
                e1 = Evaluator(Comparison(model(det, c1), model(det, ref), gt, ids), a.splits, B)
                e2 = Evaluator(Comparison(model(det, c2), model(det, ref), gt, ids), a.splits, B)
                pt = e1.split_point[DEC_SPLIT]["dDECE"] - e2.split_point[DEC_SPLIT]["dDECE"]
                r = np.array([x["dDECE"] - y["dDECE"] for x, y in zip(e1.reps, e2.reps)]); r = r[np.isfinite(r)]
                pg = (1 + (r <= 0).sum()) / (len(r) + 1); pl = (1 + (r >= 0).sum()) / (len(r) + 1)
                ci = [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))] if len(r) else [float("nan")] * 2
                rec = {"point": float(pt), "ci95": ci, "p": float(min(1.0, 2 * min(pg, pl)))}
                if nm == "b_headfp16":
                    base = e1.split_point[DEC_SPLIT]["dDECE"]; rec["recovery_share"] = float(pt / base) if base else float("nan")
                expl[f"{det}/{nm}"] = rec
    for k, pa in zip(list(expl), holm([v["p"] for v in expl.values()])):
        expl[k]["p_holm"] = pa
    D["exploratory"] = expl
    hp1t, hp2t, f5t = D["H-P1"]["TRUE"], D["H-P2"]["TRUE"], D["F5"]["TRUE"]
    if hp1t and hp2t and f5t:
        dec = "GO_STRONG"
    elif hp1t or hp2t or f5t:
        dec = "GO_WEAK"
    elif nogo:
        dec = "NO_GO"
    else:
        dec = "INCONCLUSIVE (treated as GO_WEAK)"
    D["decision"] = dec
    D["runtime_s"] = round(time.time() - t0, 1)
    json.dump(D, open(a.out, "w"), indent=1, default=float)
    print(json.dumps({"decision": dec, "H-P1": hp1t, "H-P2": hp2t, "F5": f5t, "NO_GO": nogo, "E": E, "runtime_s": D["runtime_s"]}))


if __name__ == "__main__":
    main()
