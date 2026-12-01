# -*- coding: utf-8 -*-
"""Deviation D8 driver (rtdetrv2_r18 only). usage: run_d8.py <stage: quant|engine|infer> <cfg e.g. Q3_s0_d8>
quant: quantize_d8.py + fix_qdq_for_trt.py (CPU). engine/infer need GPU_LOCK held by the caller. Logs to logs/run_d8_steps.jsonl."""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
W = "<DATA_ROOT>"; PY = os.path.expanduser("~/h30/venv/bin/python"); DET = "rtdetrv2_r18"
STEPLOG = os.path.join(ROOT, "logs", "run_d8_steps.jsonl")


def run(name, cmd):
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    rec = {"step": name, "rc": r.returncode, "s": round(time.time() - t0, 1), "at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "tail": (r.stdout[-600:] + r.stderr[-1500:]) if r.returncode else r.stdout[-500:]}
    with open(STEPLOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec)[:600], flush=True)
    return r.returncode == 0


def main():
    stage, cfg = sys.argv[1], sys.argv[2]
    q, s = cfg.split("_")[0], int(cfg.split("_")[1][1:])
    onnx_f, fix_f = f"{W}/onnx/{DET}_{cfg}.onnx", f"{W}/onnx_fix/{DET}_{cfg}.onnx"
    eng, raw = f"{W}/engines/{DET}/{cfg}.engine", os.path.join(ROOT, "raw", DET, cfg + ".npz")
    ok = True
    if stage == "quant":
        if not os.path.exists(onnx_f):
            ok = run(f"d8 quant {cfg}", [PY, os.path.join(HERE, "quantize_d8.py"), DET, q, str(s), "--tag", cfg])
        if ok and not os.path.exists(fix_f):
            os.makedirs(os.path.dirname(fix_f), exist_ok=True)
            ok = run(f"d8 fixqdq {cfg}", [PY, os.path.join(HERE, "fix_qdq_for_trt.py"), onnx_f, fix_f])
    elif stage == "engine":
        if not os.path.exists(eng):
            ok = run(f"d8 build {cfg}", [PY, os.path.join(HERE, "build_engine.py"), fix_f, eng, "int8"])
    elif stage == "infer":
        if not os.path.exists(raw):
            ok = run(f"d8 infer {cfg}", [PY, os.path.join(HERE, "infer.py"), DET, cfg, "trt", eng, "val"])
    print("D8_STAGE", stage, cfg, "ok" if ok else "FAILED", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
