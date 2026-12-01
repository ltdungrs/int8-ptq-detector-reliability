# -*- coding: utf-8 -*-
"""Export FP32 static-shape ONNX for D1-D3 into <DATA_ROOT>/onnx/<det>_fp32.onnx (+ RetinaNet anchors.npz)."""
import os, shutil, sys
import numpy as np
import torch
import onnx

W = "<DATA_ROOT>"
OUT = os.path.join(W, "onnx")
os.makedirs(OUT, exist_ok=True)


def yolox():
    m = onnx.load(os.path.join(W, "models", "yolox_s.onnx"))
    print("yolox inputs", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input],
          "outputs", [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output], "opset", m.opset_import[0].version)
    shutil.copy(os.path.join(W, "models", "yolox_s.onnx"), os.path.join(OUT, "yolox_s_fp32.onnx"))


def rtdetr():
    rd = os.path.expanduser("~/h30/RT-DETR/rtdetrv2_pytorch")
    sys.path.insert(0, rd)
    cwd = os.getcwd(); os.chdir(rd)
    from src.core import YAMLConfig
    cfg = YAMLConfig("configs/rtdetrv2/rtdetrv2_r18vd_120e_coco.yml")
    ck = torch.load(os.path.join(W, "models", "rtdetrv2_r18vd_120e_coco_rerun_48.1.pth"), map_location="cpu")
    st = ck["ema"]["module"] if "ema" in ck else ck["model"]
    cfg.model.load_state_dict(st)
    os.chdir(cwd)

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.m = cfg.model.deploy()

        def forward(self, x):
            o = self.m(x)
            return o["pred_logits"], o["pred_boxes"]

    m = M().eval()
    x = torch.rand(1, 3, 640, 640)
    with torch.no_grad():
        torch.onnx.export(m, x, os.path.join(OUT, "rtdetrv2_r18_fp32.onnx"), input_names=["images"],
                          output_names=["pred_logits", "pred_boxes"], opset_version=17, do_constant_folding=True)


def retinanet():
    import torchvision
    from torchvision.models.detection import retinanet_resnet50_fpn_v2, RetinaNet_ResNet50_FPN_V2_Weights
    from torchvision.models.detection.image_list import ImageList
    m = retinanet_resnet50_fpn_v2(weights=RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1).eval()

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.b, self.h = m.backbone, m.head

        def forward(self, x):
            f = list(self.b(x).values())
            o = self.h(f)
            return o["cls_logits"], o["bbox_regression"]

    x = torch.zeros(1, 3, 800, 800)
    with torch.no_grad():
        feats = list(m.backbone(x).values())
        anchors = m.anchor_generator(ImageList(x, [(800, 800)]), feats)[0].numpy()
        sizes = [f.shape[2] * f.shape[3] * 9 for f in feats]
        torch.onnx.export(M().eval(), x, os.path.join(OUT, "retinanet_v2_fp32.onnx"), input_names=["images"],
                          output_names=["cls_logits", "bbox_regression"], opset_version=17, do_constant_folding=True)
    np.savez(os.path.join(OUT, "retinanet_v2_anchors.npz"), anchors=anchors.astype(np.float32), level_sizes=np.array(sizes))
    print("retinanet anchors", anchors.shape, sizes, "torchvision", torchvision.__version__)


if __name__ == "__main__":
    for f in sys.argv[1:] or ["yolox", "rtdetr", "retinanet"]:
        globals()[f]()
        print("exported", f)
