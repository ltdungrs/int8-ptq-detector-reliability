# -*- coding: utf-8 -*-
"""Build a TensorRT engine. usage: build_engine.py <onnx> <engine> <mode: fp32|fp16|int8|int8fp16|strong>
No timing cache is loaded or saved (fresh tactic selection each build); state recorded in the .json sidecar."""
import hashlib, json, os, sys, time
import tensorrt as trt


def main():
    src, dst, mode = sys.argv[1:4]
    lg = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(lg)
    # strong (deviation D6, 2026-11-29): STRONGLY_TYPED network, no precision flags; TRT takes every tensor type from the ONNX.
    # Used for Q5 only: ModelOpt 0.48 int8 default (high_precision_dtype="fp16") emits an FP16 graph that a weakly typed
    # INT8-only builder rejects ("fp16 precision has been set ... but fp16 is not configured in the builder").
    net = b.create_network((1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)) if mode == "strong" else 0)
    p = trt.OnnxParser(net, lg)
    with open(src, "rb") as f:
        if not p.parse(f.read()):
            for i in range(p.num_errors):
                print("PARSE_ERR", p.get_error(i))
            sys.exit(2)
    c = b.create_builder_config()
    c.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    if mode in ("fp16", "int8fp16"):
        c.set_flag(trt.BuilderFlag.FP16)
    if mode in ("int8", "int8fp16"):
        c.set_flag(trt.BuilderFlag.INT8)
    t0 = time.time()
    ser = b.build_serialized_network(net, c)
    if ser is None:
        print("BUILD_FAILED"); sys.exit(3)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "wb") as f:
        f.write(ser)
    info = {"onnx": src, "onnx_sha256": hashlib.sha256(open(src, "rb").read()).hexdigest(), "engine": dst,
            "engine_sha256": hashlib.sha256(bytes(ser)).hexdigest(), "mode": mode, "trt": trt.__version__,
            "timing_cache": "none (fresh builder, no cache loaded/saved)", "build_s": round(time.time() - t0, 1),
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S%z")}
    json.dump(info, open(dst + ".json", "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
