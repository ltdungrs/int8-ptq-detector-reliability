# -*- coding: utf-8 -*-
"""Explicit QDQ PTQ (plan §6.4). usage: quantize.py <det> <q> <seed> [--exclude-prefix p1,p2] [--tag name]
q in Q1 (per-channel MinMax), Q2 (per-channel Entropy), Q3 (per-channel Percentile 99.999), Q4 (per-tensor MinMax), Q5 (ModelOpt).
Calibration set = S_PTQ seed <seed> (512 COCO train2017 images). Output <DATA_ROOT>/onnx/<det>_<tag>.onnx"""
import argparse, os, sys, time
import numpy as np
import onnx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h30lib as L

O = os.path.join(L.WORK, "onnx")


def calib_array(det, seed):
    """Deviation 2026-11-28: cached as a disk .npy and opened memory-mapped (RetinaNet's 512-image array does not fit
    WSL RAM next to activations). Same images, same order, same preprocessing."""
    cache = os.path.join(L.WORK, "calib_cache", f"{det}_s{seed}.npy")
    if not os.path.exists(cache):
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        items = L.sptq_list(seed)
        x0 = L.preprocess(det, L.load_bgr(items[0][1]))[0]
        mm = np.lib.format.open_memmap(cache + ".tmp.npy", mode="w+", dtype=np.float32, shape=(len(items),) + x0.shape[1:])
        for k, (_, p) in enumerate(items):
            mm[k] = L.preprocess(det, L.load_bgr(p))[0][0]
        mm.flush(); del mm
        os.replace(cache + ".tmp.npy", cache)
    return np.load(cache, mmap_mode="r")


class Reader:
    def __init__(self, arr, name):
        self.arr, self.name, self.i = arr, name, 0

    def get_next(self):
        if self.i >= len(self.arr):
            return None
        self.i += 1
        return {self.name: np.ascontiguousarray(self.arr[self.i - 1:self.i])}

    def rewind(self):
        self.i = 0


CHUNK = 16


class _ListReader:
    def __init__(self, items):
        self.items = items

    def get_next(self):
        return self.items.pop(0) if self.items else None


def patch_ort_calibrators():
    """Deviation 2026-11-28 (before any inference): ORT 1.32 MinMaxCalibrater drops collected outputs when it reaches
    CalibMaxIntermediateOutputs (clear without compute -> 'No data is collected'), and the histogram calibrators keep all 512
    images' activations in RAM (WSL OOM kill). MinMax: compute+merge ranges before each clear (identical to one-pass min/max).
    Histogram (Entropy/Percentile): feed collect_data in chunks of CHUNK images; ORT's HistogramCollector merges incrementally."""
    from onnxruntime.quantization import calibrate as C

    def mm_clear(self):
        if self.intermediate_outputs:
            C.MinMaxCalibrater.compute_data(self)
        self.intermediate_outputs = []
    C.MinMaxCalibrater.clear_collected_data = mm_clear
    orig = C.HistogramCalibrater.collect_data

    def hist_collect(self, reader):
        while True:
            batch = []
            while len(batch) < CHUNK:
                x = reader.get_next()
                if not x:
                    break
                batch.append(x)
            if not batch:
                break
            orig(self, _ListReader(batch))
    C.HistogramCalibrater.collect_data = hist_collect
    orig_coll = C.HistogramCollector.collect

    def finite_collect(self, name_to_arr):
        # RT-DETR attention masks hold -inf; numpy.histogram rejects them. Non-finite values are dropped (deviation 2026-11-28).
        clean = {}
        for k, v in name_to_arr.items():
            arrs = [np.asarray(a) for a in v]
            if all(a.dtype.kind == "f" for a in arrs) and not all(np.isfinite(a).all() for a in arrs):
                f = np.concatenate([a[np.isfinite(a)].ravel() for a in arrs])
                clean[k] = [f if f.size else np.zeros(1, np.float32)]
            else:
                clean[k] = v
        return orig_coll(self, clean)
    C.HistogramCollector.collect = finite_collect


def region_nodes(det, m, region):
    """YOLOX-S official ONNX has numeric node names: by YOLOX-S architecture the first 35 Conv nodes are CSPDarknet,
    Conv 36-59 are PAFPN (neck), Conv 60-83 the decoupled head. RT-DETRv2 export keeps module paths."""
    nodes = list(m.graph.node)
    if det == "rtdetrv2_r18":
        pre = {"head": ("/m/decoder",), "neckhead": ("/m/encoder", "/m/decoder")}[region]
        return [n.name for n in nodes if n.name.startswith(pre)]
    conv_idx = [k for k, n in enumerate(nodes) if n.op_type == "Conv"]
    assert len(conv_idx) == 83, len(conv_idx)
    start = conv_idx[59] if region == "head" else conv_idx[35]
    return [n.name for n in nodes[start:]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("det"); ap.add_argument("q"); ap.add_argument("seed", type=int)
    ap.add_argument("--exclude-prefix", default=""); ap.add_argument("--tag", default=None)
    ap.add_argument("--exclude-region", default="", help="head | neckhead")
    a = ap.parse_args()
    global CHUNK
    if a.det in ("retinanet_v2", "rtdetrv2_r18"):
        CHUNK = 2
    tag = a.tag or f"{a.q}_s{a.seed}"
    src = os.path.join(O, f"{a.det}_fp32.onnx")
    final = os.path.join(O, f"{a.det}_{tag}.onnx")
    dst = final[:-5] + ".partial.onnx"  # atomic: renamed to final only after a complete write
    t0 = time.time()
    arr = calib_array(a.det, a.seed)
    print("calib", arr.shape, "prep_s", round(time.time() - t0, 1), flush=True)
    pp = os.path.join(O, f"{a.det}_fp32_pp.onnx")
    if a.q != "Q5" and not os.path.exists(pp):
        from onnxruntime.quantization.shape_inference import quant_pre_process
        quant_pre_process(src, pp, skip_symbolic_shape=True)
    m = onnx.load(src if a.q == "Q5" else pp)
    iname = m.graph.input[0].name
    excl = []
    if a.exclude_region:
        excl = region_nodes(a.det, m, a.exclude_region)
    if a.exclude_prefix:
        pre = a.exclude_prefix.split(",")
        excl = [n.name for n in m.graph.node if any(n.name.startswith(p) for p in pre)]
    print("nodes", len(m.graph.node), "excluded", len(excl), flush=True)
    if a.q == "Q5":
        from modelopt.onnx.quantization import quantize as mq
        import modelopt
        mq(onnx_path=src, quantize_mode="int8", calibration_data={iname: arr}, output_path=dst,
           nodes_to_exclude=excl or None)
        print("modelopt", modelopt.__version__)
    else:
        from onnxruntime.quantization import quantize_static, QuantFormat, QuantType, CalibrationMethod
        patch_ort_calibrators()
        meth = {"Q1": CalibrationMethod.MinMax, "Q2": CalibrationMethod.Entropy, "Q3": CalibrationMethod.Percentile,
                "Q4": CalibrationMethod.MinMax}[a.q]
        extra = {"ActivationSymmetric": True, "WeightSymmetric": True, "CalibMaxIntermediateOutputs": CHUNK,
                 "CalibTensorRangeSymmetric": True}
        if a.q == "Q3":
            extra["CalibPercentile"] = 99.999
        quantize_static(pp, dst, Reader(arr, iname), quant_format=QuantFormat.QDQ, per_channel=(a.q != "Q4"),
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, calibrate_method=meth,
                        nodes_to_exclude=excl, extra_options=extra)
    onnx.load(dst)
    os.replace(dst, final)
    print("wrote", final, os.path.getsize(final), "total_s", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
