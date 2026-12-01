# -*- coding: utf-8 -*-
"""H30 pilot shared code: preprocessing, decoding, NMS, TRT/ORT runners, raw npz writer (WSL venv)."""
import json, os
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL = "<DATASETS>/COCO/val2017"
TRAIN = "<DATA_ROOT>/train2017"
ANN = "<DATASETS>/COCO/annotations"
WORK = "<DATA_ROOT>"
COCO_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
            35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
            64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]
INPUT = {"yolox_s": (640, 640), "yolox_tiny": (416, 416), "rtdetrv2_r18": (640, 640), "retinanet_v2": (800, 800)}
MAXDET = 100
PRE_TOPK = 1000


def load_bgr(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    assert im is not None, path
    return im


def preprocess(det, im):
    h, w = im.shape[:2]
    H, W = INPUT[det]
    if det in ("yolox_s", "yolox_tiny"):
        r = min(H / h, W / w)
        out = np.full((H, W, 3), 114, np.uint8)
        out[:int(h * r), :int(w * r)] = cv2.resize(im, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
        x = out.transpose(2, 0, 1).astype(np.float32)
        meta = (r, r, w, h)
    elif det == "rtdetrv2_r18":
        out = cv2.resize(im[:, :, ::-1], (W, H), interpolation=cv2.INTER_LINEAR)
        x = out.transpose(2, 0, 1).astype(np.float32) / 255.0
        meta = (W / w, H / h, w, h)
    else:
        r = min(H / h, W / w)
        rgb = cv2.resize(im[:, :, ::-1], (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        rgb = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        out = np.zeros((H, W, 3), np.float32)
        out[:rgb.shape[0], :rgb.shape[1]] = rgb
        x = out.transpose(2, 0, 1)
        meta = (r, r, w, h)
    return np.ascontiguousarray(x[None]), meta


def nms(boxes, scores, iou):
    order = scores.argsort()[::-1]
    keep = []
    x1, y1, x2, y2 = boxes.T
    area = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(xx2 - xx1, 0) * np.maximum(yy2 - yy1, 0)
        o = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][o <= iou]
    return np.array(keep, np.int64)


def batched_nms(boxes, scores, cls, iou):
    if len(boxes) == 0:
        return np.zeros(0, np.int64)
    off = cls.astype(np.float32)[:, None] * (boxes.max() + 1.0)
    return nms(boxes + off, scores, iou)


_GRID = {}


def yolox_grid(size=640):
    if size not in _GRID:
        g, s = [], []
        for st in (8, 16, 32):
            n = size // st
            yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            g.append(np.stack([xv, yv], -1).reshape(-1, 2)); s.append(np.full((n * n, 1), st))
        _GRID[size] = (np.concatenate(g).astype(np.float32), np.concatenate(s).astype(np.float32))
    return _GRID[size]


def postprocess(det, outs, meta, anchors=None):
    """Returns pre-NMS candidates and post-NMS detections (<=100) in original-image xyxy, coco cat ids,
    plus per-detection 80-class score vector (float16)."""
    sx, sy, w, h = meta
    if det in ("yolox_s", "yolox_tiny"):
        o = outs[0][0].astype(np.float32)
        grid, st = yolox_grid(INPUT[det][0])
        xy = (o[:, :2] + grid) * st
        wh = np.exp(o[:, 2:4]) * st
        obj = o[:, 4:5]
        clsv = obj * o[:, 5:85]
        cand = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
        cls = clsv.argmax(1); sc = clsv.max(1)
        m = sc >= 0.001
        cand, cls, sc, vec = cand[m], cls[m], sc[m], clsv[m]
        top = sc.argsort()[::-1][:PRE_TOPK * 3]
        cand, cls, sc, vec = cand[top], cls[top], sc[top], vec[top]
        keep = batched_nms(cand, sc, cls, 0.65)[:MAXDET]
    elif det == "rtdetrv2_r18":
        logits, boxes = outs[0][0].astype(np.float32), outs[1][0].astype(np.float32)
        prob = 1 / (1 + np.exp(-logits))
        flat = prob.reshape(-1)
        top = flat.argsort()[::-1][:300]
        q, cls = top // 80, top % 80
        sc = flat[top]
        b = boxes[q]
        cand = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        cand = cand * np.array([640, 640, 640, 640], np.float32)
        vec = prob[q]
        keep = np.arange(min(MAXDET, len(sc)))
    else:
        logit, reg = outs[0][0].astype(np.float32), outs[1][0].astype(np.float32)
        cand_l, sc_l, cls_l, vec_l = [], [], [], []
        start = 0
        valid = np.array(COCO_IDS)
        for n in anchors["level_sizes"]:
            lg, rg, an = logit[start:start + n], reg[start:start + n], anchors["anchors"][start:start + n]
            start += n
            p = 1 / (1 + np.exp(-lg[:, valid]))
            flat = p.reshape(-1)
            idx = np.nonzero(flat > 0.05)[0]
            idx = idx[flat[idx].argsort()[::-1][:PRE_TOPK]]
            ai, ci = idx // 80, idx % 80
            aw, ah = an[ai, 2] - an[ai, 0], an[ai, 3] - an[ai, 1]
            acx, acy = an[ai, 0] + 0.5 * aw, an[ai, 1] + 0.5 * ah
            d = rg[ai]
            dw, dh = np.minimum(d[:, 2], np.log(1000 / 16)), np.minimum(d[:, 3], np.log(1000 / 16))
            cx, cy, ww, hh = d[:, 0] * aw + acx, d[:, 1] * ah + acy, np.exp(dw) * aw, np.exp(dh) * ah
            cand_l.append(np.stack([cx - ww / 2, cy - hh / 2, cx + ww / 2, cy + hh / 2], 1))
            sc_l.append(flat[idx]); cls_l.append(ci); vec_l.append(p[ai])
        cand, sc, cls, vec = (np.concatenate(cand_l), np.concatenate(sc_l), np.concatenate(cls_l), np.concatenate(vec_l))
        keep = batched_nms(cand, sc, cls, 0.5)[:MAXDET]
    scale = np.array([sx, sy, sx, sy], np.float32)
    cand = cand / scale
    cand[:, [0, 2]] = cand[:, [0, 2]].clip(0, w); cand[:, [1, 3]] = cand[:, [1, 3]].clip(0, h)
    pre = (cand.astype(np.float32), sc.astype(np.float32), cls.astype(np.int16))
    post = (cand[keep].astype(np.float32), sc[keep].astype(np.float32), cls[keep].astype(np.int16), vec[keep].astype(np.float16))
    return pre, post


class RawWriter:
    def __init__(self):
        self.ids, self.n, self.b, self.s, self.c, self.v = [], [], [], [], [], []
        self.pn, self.pb, self.ps, self.pc = [], [], [], []

    def add(self, iid, pre, post):
        self.ids.append(iid)
        self.n.append(len(post[1])); self.b.append(post[0]); self.s.append(post[1]); self.c.append(post[2]); self.v.append(post[3])
        self.pn.append(len(pre[1])); self.pb.append(pre[0].astype(np.float16)); self.ps.append(pre[1].astype(np.float16)); self.pc.append(pre[2])

    def save(self, post_path, pre_path):
        cat = lambda L, d: np.concatenate(L) if L else np.zeros((0,) + d)
        os.makedirs(os.path.dirname(post_path), exist_ok=True); os.makedirs(os.path.dirname(pre_path), exist_ok=True)
        np.savez_compressed(post_path, image_id=np.array(self.ids, np.int64), n=np.array(self.n, np.int32),
                            boxes=cat(self.b, (4,)), scores=cat(self.s, ()), labels=cat(self.c, ()), probs80=cat(self.v, (80,)))
        np.savez_compressed(pre_path, image_id=np.array(self.ids, np.int64), n=np.array(self.pn, np.int32),
                            boxes=cat(self.pb, (4,)), scores=cat(self.ps, ()), labels=cat(self.pc, ()))


class TRTRunner:
    def __init__(self, engine_path):
        import tensorrt as trt, torch
        self.torch = torch
        self.logger = trt.Logger(trt.Logger.ERROR)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in self.names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in self.names if n not in self.inputs]
        dt = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32, trt.int64: torch.int64}
        self.buf = {n: torch.empty(tuple(self.engine.get_tensor_shape(n)), dtype=dt[self.engine.get_tensor_dtype(n)], device="cuda")
                    for n in self.names}
        for n in self.names:
            self.ctx.set_tensor_address(n, self.buf[n].data_ptr())
        self.stream = torch.cuda.Stream()

    def __call__(self, x):
        self.buf[self.inputs[0]].copy_(self.torch.from_numpy(x))
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return [self.buf[n].float().cpu().numpy() for n in self.outputs]


class ORTRunner:
    def __init__(self, onnx_path, threads=6):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
        self.s = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name
        self.out = [o.name for o in self.s.get_outputs()]

    def __call__(self, x):
        return self.s.run(self.out, {self.inp: x})


def image_list(split="val"):
    if split == "val":
        val = json.load(open(os.path.join(ANN, "instances_val2017.json")))
        return [(im["id"], os.path.join(VAL, im["file_name"])) for im in sorted(val["images"], key=lambda r: r["id"])]
    raise ValueError(split)


def sptq_list(seed):
    ids = [int(x) for x in open(os.path.join(ROOT, "splits", f"s_ptq_seed{seed}.txt")).read().split()]
    return [(i, os.path.join(TRAIN, "%012d.jpg" % i)) for i in ids]
