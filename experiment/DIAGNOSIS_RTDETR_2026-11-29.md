# Diagnosis: INT8 collapse of rtdetrv2_r18 (and retinanet_v2) in H30 (2026-11-29)

Read-only diagnosis. No fix applied, no config re-run, no GPU use, no plan change. Inspection: ONNX graph and initializer reads (nice 19, WSL venv), raw/*.npz score statistics, metrics/decision.json, scripts/quantize.py, h30lib.py, export_onnx.py, fix_qdq_for_trt.py, logs/run_pilot_steps.jsonl. The topic verdict is deliberately left out.

## 1. Evidence (A1 mAP from metrics/decision.json "map"; max score and n(score>=0.25) from raw/)
| det / cfg | mAP | d vs fp32 | max score | n det >=0.25 |
|---|---|---|---|---|
| rtdetrv2 fp32 / fp16 | 47.89 / 47.87 | - | 0.982 | 113.6k |
| rtdetrv2 Q1_s0 (MinMax, per-channel) | 0.00 | -47.9 | 0.367 | 22 |
| rtdetrv2 Q4_s0 (MinMax, per-tensor) | 0.00 | -47.9 | 0.326 | 15 |
| rtdetrv2 Q2_s0 (Entropy) | 5.14 | -42.7 | 0.938 | 19.3k |
| rtdetrv2 Q3_s0 (Percentile, TRT) | 4.54 | -43.3 | 0.952 | 26.5k |
| rtdetrv2 ort_Q3_s0 (same QDQ file, ORT-CPU) | 0.00 | -47.9 | 0.385 | 161 |
| rtdetrv2 Q5_s0 (ModelOpt) | 0.00 | -47.9 | 0.248 | 0 |
| rtdetrv2 bbonly_Q3_s0 (INT8 backbone only) | not in map | - | 0.982 | 112.4k (about fp32) |
| rtdetrv2 headfp16_Q3_s0 (Q3, decoder in FP16) | 47.32 | -0.56 | 0.983 | 111.8k |
| yolox_s Q1..Q4 | 38.1 / 38.5 / 38.9 / 35.5 | -2.3 / -1.9 / -1.5 / -4.9 | 0.98-1.03 | about 34-35k vs 36.6k |
| retinanet Q1 / Q4 | 0.013 / 0.015 | -40.1 | 0.904 | 14.6k / 10.2k vs 61.8k |
| retinanet Q2 / Q3 / ort_Q3 | 1.33 / 16.25 / 12.44 | -38.8 / -23.9 / -27.7 | 0.9989 / 0.9998 | 30k / 139k / 122k |
| retinanet Q5 | 0.005 | -40.1 | exactly 0.5000 | 5000 (one per image) |

Note: not even yolox_s meets |dmAP|<=1.0 (best Q3 -1.46), so E would be empty regardless of rtdetrv2/retinanet.

## 2. Likely cause for rtdetrv2 Q1_s0 / Q4_s0: pipeline defect (calibration range = +inf)
In the shipped QDQ files of rtdetrv2 Q1_s0 and Q4_s0, exactly two activation QuantizeLinear scales are `inf`: `/m/decoder/Add_output_0_QuantizeLinear` and `/m/decoder/GatherElements_output_0_QuantizeLinear`. That tensor is the encoder-proposal box logits plus `m.decoder.anchors`; RT-DETR writes +inf into invalid anchors, so MinMax calibration records max=inf, scale=inf, and the proposal boxes that pass through it are destroyed. This matches boxes of [0,0,0,0] and the low scores.
Q2/Q3 (histogram) have finite scales for the same nodes (Q3: 0.164) because patch_ort_calibrators() in scripts/quantize.py replaces HistogramCollector.collect with `finite_collect` (added for the -inf attention masks, deviation 2026-11-28). That patch is NOT applied to MinMaxCalibrater, so Q1/Q4 were calibrated on the raw inf range. yolox_s Q1 has no non-finite scale and is healthy, consistent with an RT-DETR-specific defect.

## 3. Second, independent cause for ALL rtdetrv2 INT8 configs (Q2/Q3/ORT/Q5 also fail): quantization scope covers the decoder
Even with finite scales Q2/Q3 reach only about 5 mAP, while Q3 with the decoder kept in FP16 (headfp16) gives 47.3 mAP (exploratory (b): recovery_share 0.98) and an INT8 backbone alone keeps 112k detections. The damage is in encoder/decoder. quantize_static ran with the default operator set and no exclusions (log: "nodes 566 excluded 0"), so 543 activation tensors are quantized, including Softmax (7; symmetric INT8 wastes half the range of a [0,1] output), LayerNormalization (12), Sigmoid (32), MatMul (8, attention), GridSample (9, deformable attention), Sub/Div/ReduceSum/Clip/Gather/Split, and the anchor/inverse-sigmoid path.
ort_Q3_s0 (ORT-CPU applies every Q/DQ literally) is fully collapsed (0 mAP) whereas TRT Q3 (honours Q/DQ only where it fuses an INT8 kernel) is merely badly degraded. That gap is the signature of precision loss in non-conv transformer ops, not of a bad build. Output tensors are also per-tensor symmetric INT8: pred_logits step 0.078, pred_boxes step 0.0079 (about 5 px at 640); extra error but not the main driver.

## 4. Is retinanet_v2 affected by the same defect?
The inf-scale defect: NO. Retinanet Q1 has no non-finite scale (14 activation scales >10, e.g. layer2.1 relu_2 = 16.8: ordinary MinMax outlier stretch). The collapse itself: the same class of problem (default full-graph PTQ, no exclusions) in a different place. All five retinanet INT8 configs lose 24-40 mAP. Suspects, unproven because no excluded-region retinanet run exists to isolate them: (a) 40 InstanceNormalization nodes (the head's GroupNorm exported as InstanceNorm+Reshape) quantized per-tensor; (b) coarse INT8 steps on the two outputs: cls_logits 0.37 (Q3) / 0.56 (Q1), bbox_regression 0.13 (Q3) / 0.27 (Q1), while torchvision deltas are O(0.1); (c) MinMax outliers (Q1/Q4).
Q5 retinanet is a separate build-level failure: every detection scores exactly 0.5 = sigmoid(0), i.e. constant zero logits, which points to a broken engine (strongly-typed ModelOpt FP16 path) rather than quantization noise. yolox Q5 is also bad (-24.6 mAP, 4.9k vs 36k detections).

## 5. Pipeline defect or genuine INT8 property?
- rtdetrv2 Q1/Q4: pipeline defect, fixable (non-finite values in MinMax calibration).
- The rest of the rtdetrv2 collapse and the retinanet collapse: not shown to be an irreducible INT8 limit. They follow from our recipe (default PTQ over every op, no sensitive-node exclusion, symmetric INT8 on softmax/outputs) plus the Q5 build path. What was measured is "naive full-graph ORT-QDQ PTQ", not best-effort INT8, for these two models. headfp16 = 47.3 mAP shows a nearly lossless mixed-precision rtdetrv2 exists. Whether a mixed retinanet passes the gate is not established.

## 6. Cheapest fix and time estimate (NOT applied; needs deviation entry and user approval; Tier B changes the pre-registered quantization recipe)
Tier A, bug fix only: make MinMax calibration ignore non-finite values (same idea as finite_collect) and re-quantize rtdetrv2 Q1_s0 and Q4_s0. Quantization about 4.3 min each (measured 253-256 s); TRT INT8 build about 5-10 min each (assumed; fp16 build took 395 s); 5000-image inference about 10-20 min each on GPU (assumed). About 1-1.5 h total. Expected outcome: Q1/Q4 rise to about the Q2/Q3 level (roughly 4-6 mAP), still failing the gate, so it does not change A1 alone.
Tier B, scope fix (the one that could matter): quantize only Conv/MatMul/Gemm (op_types_to_quantize), keep Softmax, LayerNorm, Sigmoid, GridSample, anchor/inverse-sigmoid path and output heads in FP, for rtdetrv2 Q1-Q4. Quantization: Q1/Q4 about 4.3 min each, Q2/Q3 about 24-32 min each (measured 1437-2062 s), so about 1.2 h CPU for 4 configs, plus about 1.1 h if Q3_s1/s2 are redone. Engine build + inference about 20-30 min per config (assumed). Total about 3-5 h wall, CPU-heavy: run only after P10 E1 finishes.
Retinanet (only if wanted): op restriction plus excluding InstanceNorm/output heads; quantization is slow (Q1/Q4 16-20 min, Q2/Q3 69-72 min each, Q3 seeds 70-100 min), so about 4-6 h for Q1-Q4 plus a Q5 rebuild. Do a one-config probe first (Q3 with InstanceNorm and heads excluded, about 70 min) to learn which suspect matters.
Decision step: last run 4.2 h CPU for all configs. Re-running with only the affected configs replaced should cost about 1.5-3 h (upper bound 4.2 h); run it once, after all re-quantized raw outputs exist.
Suggested order: (1) user decides whether Tier B is an admissible deviation or whether the current result stays reported as "naive PTQ collapses on transformer and GroupNorm detectors"; (2) if admitted, write deviation D8 before any run; (3) probe one rtdetrv2 config (Q3_s0, Tier B scope; about 30 min quantization plus 30 min engine and inference) to confirm recovery before the 4-6 h batch.

## 7. Caveats
The inf origin was read from the graph (Add of enc_bbox_head output with `m.decoder.anchors`) and from the stored scale values; the calibrator was not re-executed. n(score>=0.25) counts come from the stored post-NMS/top-300 detections and are for relative comparison only. INT8 engine build and per-config inference times are assumptions; quantization times are measured (run_pilot_steps.jsonl).
