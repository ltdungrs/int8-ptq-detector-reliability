# Deviation D8 (2026-11-30): re-quantise rtdetrv2_r18 Q1-Q4 with two recipe fixes

Logged and committed BEFORE any D8 run (no D8 file exists in <DATA_ROOT> or raw/). Authority: user order 2026-11-30 "CHAY H30 TRUOC DI",
scope approved by the coordinator: rtdetrv2_r18 only, Fix 1 (Cach A) + Fix 2 (Cach B). Reason and evidence: DIAGNOSIS_RTDETR_2026-11-29.md
(commit 09b2ac2d), sections 2, 3, 6.

## Why
1. rtdetrv2 Q1_s0 / Q4_s0 (MinMax): two activation QuantizeLinear scales are `inf` (/m/decoder/Add_output_0 = enc proposal logits + anchors with
   +inf in invalid anchors, and /m/decoder/GatherElements_output_0). The histogram calibrators already drop non-finite values (deviation D3,
   finite_collect); the MinMax calibrator did not. mAP 0.00 for both. This is a pipeline defect.
2. Even with finite scales, Q2/Q3 reach only 4.5-5.1 mAP (fp32 47.9) while Q3 with the decoder in FP16 (headfp16) reaches 47.32. The default
   recipe quantised 543 activation tensors including Softmax, LayerNorm, Sigmoid, GridSample and the anchor path. This is a recipe choice, not
   an INT8 limit.

## Fix 1 (Cach A) - MinMax ignores non-finite values
New script scripts/quantize_d8.py (copy of the frozen scripts/quantize.py; the original is not modified). After ORT builds the augmented
calibration graph, every ReduceMin/ReduceMax input of dtype float32 is masked: x_fin = Where(IsInf(x) or IsNaN(x), +/-FLT_MAX, x)
(+FLT_MAX for ReduceMin, -FLT_MAX for ReduceMax), so non-finite elements never set the range. Finite tensors give identical min/max. Same idea as
finite_collect for the histogram methods. Applies to Q1 and Q4 (MinMax); Q2/Q3 keep the existing finite_collect.

## Fix 2 (Cach B) - quantise only Conv / MatMul / Gemm; heads in FP
quantize_static gets op_types_to_quantize = [Conv, MatMul, Gemm] (so Softmax, LayerNormalization, Sigmoid, GridSample, Add/Sub/Div/Mul, Clip,
Gather*, the anchor / inverse-sigmoid path stay FP32) and nodes_to_exclude = every node whose name starts with
/m/decoder/decoder/dec_bbox_head, /m/decoder/decoder/dec_score_head, /m/decoder/enc_bbox_head, /m/decoder/enc_score_head
(the output heads and the encoder-proposal heads stay FP32). Weights/activations stay INT8 symmetric, per-channel for Q1-Q3, per-tensor for Q4,
calibration set S_PTQ seed 0 (512 images), chunking, percentile 99.999, all as before. Same Q/DQ-for-TRT fix (D6, fix_qdq_for_trt.py) and same
INT8-flag TRT build (mode int8, non-quantised layers FP32) and same infer.py.

## Affected configs and new names (existing files are NOT overwritten or deleted)
| new config | replaces in the D8 decision input | old (kept in the record) |
|---|---|---|
| rtdetrv2_r18/Q3_s0_d8 (probe first) | Q3_s0 | Q3_s0 (4.54 mAP) |
| rtdetrv2_r18/Q1_s0_d8 | Q1_s0 | Q1_s0 (0.00) |
| rtdetrv2_r18/Q2_s0_d8 | Q2_s0 | Q2_s0 (5.14) |
| rtdetrv2_r18/Q4_s0_d8 | Q4_s0 | Q4_s0 (0.00) |
ONNX: <DATA_ROOT>/onnx/rtdetrv2_r18_<cfg>.onnx, onnx_fix/ likewise; engines engines/rtdetrv2_r18/<cfg>.engine; raw raw/rtdetrv2_r18/<cfg>.npz (gitignored).
Not changed and not re-run: yolox_s, retinanet_v2, rtdetrv2 fp32/fp16, Q5, Q3_s1/s2, headfp16, rebuild, ORT runs. The decision script reads only
*_s0 for Q1-Q5 plus fp32, Q3_s0_rebuild/headfp16 (exploratory), so Q3 seeds s1/s2 are not required for the A1 label and are not re-run.

## Decision step
Run once after all four D8 raw outputs exist, on a directory raw_d8/ that links the unchanged raw files of yolox_s, retinanet_v2 and the rtdetrv2
fp32/fp16/Q5/exploratory files, and presents the four D8 files under the names Q1_s0 .. Q4_s0 (symlinks only, no copy). Script: the D7 script
h30_decision_d7.py unchanged unless a change is logged here. No threshold, gate, seed, Holm step, TOST rule or S8 label logic changes. The A1 label
produced this way is reported as "A1 under D8, conditional on D8"; the original A1 (D7, naive PTQ) stays in the record unchanged.

## Stop rule
Probe Q3_s0_d8 first. If it is not clearly better than old Q3_s0 (4.5 vs 47.9 mAP) or the build/inference does not run cleanly, stop and report; no further configs.

## Addendum (2026-11-30, after the runs; no threshold, gate, seed, Holm step, TOST rule or label logic touched)
- Decision input directory: <WORKDIR>/raw_d8 (WSL ext4, symlinks only; scripts/d8_mk_raw_d8.sh, scripts/d8_rm_mismatch.sh). The four D8 files were presented as rtdetrv2_r18 Q1_s0..Q4_s0.
  To avoid exploratory comparisons that would mix a D8 file with a naive-PTQ file, the old rtdetrv2 headfp16_Q3_s0, Q3_s0_rebuild, ort_Q3_s0 and bbonly/bbint8 files were NOT linked,
  so rtdetrv2 exploratory (b), (d), (e) were not computed under D8 (the script skips them when a file is missing). Exploratory (a) Q1 vs Q3 for rtdetrv2 uses D8 files for both.
- The decision script h30_decision_d7.py was run UNCHANGED (sha256 c4b9d047...9f0b), via scripts/d8_decision.sh, output metrics/decision_d8.json.
- yolox_s and retinanet_v2 inputs are the original raw files (so their rows, including their exploratory rows, are identical to metrics/decision.json).
- Per-config mAP of the D8 files was also computed by scripts/eval_map_d8.py (same compute_map) for the probe stop rule.
