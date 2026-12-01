# -*- coding: utf-8 -*-
"""Write env.json (plan §6.8 + A1.3b): OS/WSL/driver/library versions, pip freeze, SHA256 of weights/ONNX/engines,
per-engine timing-cache state, decision spec/script hashes + commit. usage: make_env.py <decision_script_commit>"""
import glob, hashlib, json, os, platform, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); W = "<DATA_ROOT>"


def sh(c):
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:
        return repr(e)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    env = {"host": platform.node(), "platform": platform.platform(), "kernel": platform.release(), "python": sys.version,
           "nvidia_smi": sh("nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader"),
           "cpu": sh("lscpu | grep 'Model name'"), "mem": sh("free -g | head -2"),
           "venv_size": sh("du -sh ~/h30/venv"), "data_dir_size": sh(f"du -sh {W}")}
    try:
        import torch, tensorrt, onnxruntime, onnx, numpy, scipy
        env["versions"] = {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "tensorrt": tensorrt.__version__,
                           "onnxruntime": onnxruntime.__version__, "onnx": onnx.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__}
        try:
            import modelopt; env["versions"]["modelopt"] = modelopt.__version__
        except Exception as e:
            env["versions"]["modelopt"] = repr(e)
        import torchvision; env["versions"]["torchvision"] = torchvision.__version__
    except Exception as e:
        env["versions"] = repr(e)
    env["pip_freeze"] = sh("~/h30/venv/bin/pip freeze").splitlines()
    env["rtdetr_repo_commit"] = sh("git -C ~/h30/RT-DETR rev-parse HEAD")
    env["weights_sha256"] = {os.path.basename(p): sha(p) for p in sorted(glob.glob(f"{W}/models/*"))}
    env["onnx_sha256"] = {os.path.basename(p): sha(p) for p in sorted(glob.glob(f"{W}/onnx/*.onnx"))}
    env["engines"] = {os.path.relpath(p, W): json.load(open(p)) for p in sorted(glob.glob(f"{W}/engines/**/*.json", recursive=True))}
    spec = open(os.path.join(ROOT, "..", "..", "h30_int8_conformal_edge_detector", "plan_H30_round2.md"), "rb").read().replace(b"\r\n", b"\n")
    s = spec.split(b"<!-- H30-A1-SPEC-BEGIN -->\n")[1].split(b"<!-- H30-A1-SPEC-END -->")[0]
    env["decision_spec_sha256"] = hashlib.sha256(s).hexdigest()
    env["decision_script_sha256"] = sha(os.path.join(HERE, "h30_decision.py"))
    env["decision_script_commit"] = sys.argv[1] if len(sys.argv) > 1 else None
    json.dump(env, open(os.path.join(ROOT, "env.json"), "w"), indent=1)
    print({k: env[k] for k in ("decision_spec_sha256", "decision_script_sha256", "decision_script_commit")})


if __name__ == "__main__":
    main()
