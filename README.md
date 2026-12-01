# INT8 post-training quantization and the reliability of object detectors

Code, frozen specification, decision files, logs and derived results for the manuscript
**"INT8 Post-Training Quantization and the Reliability of Object Detectors: An Inconclusive Pre-Specified Measurement"**
by Dung Le Trung, Dat Lam Quoc, Truong Nguyen Xuan, Quang Le Nhut Thanh, Trung Lam Van and Loi Truong Nguyen Thang
(FPT School of Business and Technology (FSB), FPT University, Ho Chi Minh City, Vietnam). Submitted to Machine Vision and Applications.

The study measures how TensorRT INT8 post-training quantization changes detection calibration error (D-ECE) and split-conformal
box-interval width for three COCO detectors (YOLOX-S, RT-DETRv2-R18, RetinaNet-v2) under a decision rule frozen before any INT8
output existed. The pre-specified outcome label is INCONCLUSIVE; see the paper for details.

## Contents

| Path | Content |
|---|---|
| `experiment/PREREG_2026-11-28.md` | Frozen pre-specification (decision rule, hypotheses, thresholds) and the D1-D5 notes. |
| `experiment/DEVIATION_D7_2026-11-29.md`, `DEVIATION_D8_2026-11-30.md`, `DIAGNOSIS_RTDETR_2026-11-29.md`, `RESULTS_D8_2026-11-30.md` | The deviation chain discussed in Section 5 of the paper, each written before the run it describes. |
| `experiment/scripts/` | Split generation, calibration-image download, leakage check, ONNX export, quantization (naive and D8), TensorRT engine build, inference, mAP evaluation and the decision scripts (`h30_decision.py` naive run, `h30_decision_d7.py` D7/D8 runs). |
| `experiment/metrics/` | Outputs of the decision scripts (`decision.json` naive run, `decision_d8.json` D8 run, probe files). |
| `experiment/splits/` | Calibration/test split files (COCO image identifiers), calibration-image lists with SHA256, leakage inputs. |
| `experiment/logs/`, `experiment/env.json`, `experiment/leakage_check.json` | Run logs and step journals; software/hardware inventory; leakage check. |
| `derived/make_derived.py` | Generator of every number, table and the figure in the paper (`metrics.json`, `tables/*.tex`, `figures/fig_dmap.png`). |
| `MANIFEST.txt` | Per file: SHA256 of this copy and of the unmodified original (see "Path redaction"). |
| `SHA256SUMS.txt` | SHA256 of every file in this release. |

## Reproduce the numbers, tables and figure (CPU, seconds; Python 3 with numpy and matplotlib)

```
cd derived
python make_derived.py
```

This reads `../experiment/metrics/decision.json`, `decision_d8.json`, `../experiment/env.json` and `leakage_check.json` and rewrites
`metrics.json`, `tables/*.tex` and `figures/fig_dmap.png`; the output is identical to the bundled copies (checked when the archive was built).

Re-running the decision scripts needs the per-image detection files (about 1.3 GB of `.npz`), which are not included because of
size, and the public COCO val2017 annotations:

```
python experiment/scripts/h30_decision.py --raw <raw dir> --ann <COCO>/annotations/instances_val2017.json --splits experiment/splits --out decision.json
```

Re-running inference needs the COCO images and the public detector weights; the scripts and `env.json` record versions and weight hashes.

## Data and third-party material

COCO images and annotations and the pretrained detector weights are third-party material under their own licenses and are not
redistributed here; only image identifiers, image URLs and hashes are listed.

## Path redaction

Machine-specific absolute paths and host names in logs were replaced by placeholders (`<DATA_ROOT>`, `<DATASETS>`, `<WORKDIR>`,
`<REPO>`, `<HOST>`, `<HOME>`); one sentence quoted in Vietnamese and one author-list line were replaced as well. Files marked
`REDACTED` in `MANIFEST.txt` differ from their originals only by these replacements. Hashes recorded inside logs and `env.json`
(for example the decision-script hash) refer to the unmodified originals, whose SHA256 values are listed in `MANIFEST.txt`.

## License

Code and documentation in this repository: MIT (see `LICENSE`).
