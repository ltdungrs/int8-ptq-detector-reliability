# Deviation D7 (2026-11-29): decision script crash on a degenerate quantised model

Logged before the patched script is run. The frozen script scripts/h30_decision.py (sha256 5382201a...d7f9, commit 9d98a11f) is NOT modified.

## What happened
First decision run (logs/09_decision_*.txt) ended rc=1 with `KeyError: 'cov_coord_m'` at Evaluator.summary, in evaluate("rtdetrv2_r18/Q1_s0").

## Root cause (data inspected before touching any script)
raw/ is complete (every det/cfg npz exists, 5000 images, no NaN). The crash is caused by a legitimately collapsed output, not missing input:
rtdetrv2_r18 Q1_s0 (and Q4_s0, ort_Q3_s0 likewise) has max score 0.367 (fp32: 0.982), only 22 detections with score >= 0.25, box rows of [0,0,0,0].
Against fp32 this gives 0 matched pairs P and 0 matched GT instances G. Comparison.stats() computes cov_coord_*/cov_joint_* only inside `if len(Gd["img"])`; with G empty the keys are absent, so summary("cov_coord_m") raised KeyError. (dMPIW was already NaN on that branch, hence the earlier "Mean of empty slice" warnings.)
A second latent crash of the same cause exists in exploratory (a): np.percentile on an empty replicate array (all dDECE NaN) for rtdetrv2 Q1.

## Change (copy scripts/h30_decision_d7.py; two additions, nothing else differs, see diff)
1. stats(): in the `else` branch (G empty) also set cov_coord_m/r and cov_joint_m/r to NaN, matching how dMPIW is already NaN there.
2. exploratory (a)/(b): ci95 = [NaN, NaN] when the finite replicate array is empty instead of raising.

## Pre-registration impact
None. No threshold, constant, bootstrap seed, gate, Holm step, TOST rule or S8 label logic is touched. Cases where G is non-empty (all configs that were evaluable before) take the identical code path and produce identical numbers. NaN statistics already fail every `passes` / finiteness check; collapsed configs are excluded from E by the pre-registered |dmAP| <= 1.0 gate. The collapse of those INT8 engines is a result and is reported as such.
