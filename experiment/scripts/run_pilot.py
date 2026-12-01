# -*- coding: utf-8 -*-
"""Pilot driver (plan §6.5 matrix + A1/F9). Idempotent: skips artefacts that already exist.
usage: run_pilot.py <stage> [dets]   stage in quant | engines | infer | ort | all
Logs one JSON line per step to logs/run_pilot_steps.jsonl."""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
W = "<DATA_ROOT>"; PY = os.path.expanduser("~/h30/venv/bin/python")
STEPLOG = os.path.join(ROOT, "logs", "run_pilot_steps.jsonl")
MIXED_DETS = ("yolox_s", "rtdetrv2_r18")


def run(name, cmd, out):
    if out and os.path.exists(out):
        return True
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    rec = {"step": name, "rc": r.returncode, "s": round(time.time() - t0, 1), "at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "tail": (r.stdout[-600:] + r.stderr[-1200:]) if r.returncode else r.stdout[-400:]}
    with open(STEPLOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec)[:400], flush=True)
    return r.returncode == 0


def quant_jobs(d):
    J = [(q, 0, "") for q in ("Q1", "Q2", "Q3", "Q4", "Q5")] + [("Q3", 1, ""), ("Q3", 2, "")]
    if d in MIXED_DETS:
        J += [("Q3", 0, "head"), ("Q3", 0, "neckhead")]
    return J


def qtag(q, s, reg):
    return f"{q}_s{s}" + (f"_ex{reg}" if reg else "")


def engines(d):
    """(cfg name, onnx tag or fp32, builder mode)"""
    E = [("fp32", "fp32", "fp32"), ("fp16", "fp32", "fp16")]
    E += [(f"{q}_s0", f"{q}_s0", "int8") for q in ("Q1", "Q2", "Q3", "Q4")] + [("Q5_s0", "Q5_s0", "strong")]
    E += [("Q3_s1", "Q3_s1", "int8"), ("Q3_s2", "Q3_s2", "int8"), ("Q3_s0_rebuild", "Q3_s0", "int8")]
    if d in MIXED_DETS:
        E += [("headfp16_Q3_s0", "Q3_s0_exhead", "int8fp16"), ("bbint8_nhfp16_Q3_s0", "Q3_s0_exneckhead", "int8fp16"),
              ("bbonly_Q3_s0", "Q3_s0_exneckhead", "int8")]
    return E


def onnx_path(d, tag):
    """Deviation D6 (2026-11-29): ORT-quantized QDQ graphs are read from onnx_fix/ (fix_qdq_for_trt.py: INT32 bias DQ folded,
    axis=0 on 0-d Q/DQ, YOLOX opset 11->13; ORT outputs bit-identical, logs/06_qdq_fix_equiv.log). fp32 and Q5 unchanged."""
    if tag != "fp32" and not tag.startswith("Q5"):
        return os.path.join(W, "onnx_fix", f"{d}_{tag}.onnx")
    return os.path.join(W, "onnx", f"{d}_{tag}.onnx")


def main():
    stage = sys.argv[1]
    dets = sys.argv[2].split(",") if len(sys.argv) > 2 else ["yolox_s", "rtdetrv2_r18", "retinanet_v2"]
    ok = True
    for d in dets:
        if stage in ("quant", "all"):
            for q, s, reg in quant_jobs(d):
                tag = qtag(q, s, reg)
                cmd = [PY, os.path.join(HERE, "quantize.py"), d, q, str(s), "--tag", tag] + (["--exclude-region", reg] if reg else [])
                ok &= run(f"quant {d} {tag}", cmd, os.path.join(W, "onnx", f"{d}_{tag}.onnx"))
        if stage in ("engines", "all"):
            for cfg, tag, mode in engines(d):
                eng = os.path.join(W, "engines", d, cfg + ".engine")
                ok &= run(f"build {d} {cfg}", [PY, os.path.join(HERE, "build_engine.py"), onnx_path(d, tag), eng, mode], eng)
        if stage in ("infer", "all"):
            for cfg, _, _ in engines(d):
                eng = os.path.join(W, "engines", d, cfg + ".engine")
                if os.path.exists(eng):
                    ok &= run(f"infer {d} {cfg}", [PY, os.path.join(HERE, "infer.py"), d, cfg, "trt", eng, "val"], os.path.join(ROOT, "raw", d, cfg + ".npz"))
        if stage in ("ort", "all"):
            for cfg, tag in (("ort_fp32", "fp32"), ("ort_Q3_s0", "Q3_s0")):
                ok &= run(f"ort {d} {cfg}", [PY, os.path.join(HERE, "infer.py"), d, cfg, "ort", onnx_path(d, tag), "val"],
                          os.path.join(ROOT, "raw", d, cfg + ".npz"))
    print("STAGE_DONE", stage, dets, "ok" if ok else "SOME_FAILED", flush=True)


if __name__ == "__main__":
    main()
