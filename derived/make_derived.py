# make_derived.py - generates metrics.json, tables/*.tex and figures/*.png from the frozen result files. No hand-typed numbers.
import json, os, math, hashlib
H = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(H, '..', 'experiment', 'metrics'))
NAIVE = json.load(open(os.path.join(SRC, 'decision.json'))); D8 = json.load(open(os.path.join(SRC, 'decision_d8.json')))
os.makedirs(os.path.join(H, 'tables'), exist_ok=True); os.makedirs(os.path.join(H, 'figures'), exist_ok=True)
N = {}
MINUS = '$-$'


def f(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 'n/a'
    s = ('{:+.%df}' % d if sign else '{:.%df}' % d).format(x)
    return s.replace('-', MINUS)


def put(k, v):
    N[k] = v


def ci(c, k, d=2, sign=True):
    x = c[k]
    return '%s [%s, %s]' % (f(x['point'], d, sign), f(x['ci95'][0], d, sign), f(x['ci95'][1], d, sign))


def ci_raw(x, d=2):
    return '%s [%s, %s]' % (f(x['point'], d, True), f(x['ci95'][0], d, True), f(x['ci95'][1], d, True))


for tag, D in (('naive', NAIVE), ('d8', D8)):
    put('sha_' + tag, D['script_sha256'][:12]); put('label_' + tag, D['decision'])
put('boot_B', '{:,}'.format(NAIVE['boot_B'])); put('spec_sha', NAIVE['spec_sha256'][:12])
M, M8 = NAIVE['map'], D8['map']
for det in ('yolox_s', 'rtdetrv2_r18', 'retinanet_v2'):
    put(det + '_fp32', f(M[det + '/fp32'], 2)); put(det + '_fp16', f(M[det + '/fp16'], 2))
    for q in ('Q1', 'Q2', 'Q3', 'Q4', 'Q5'):
        put('%s_%s_naive_map' % (det, q), f(M['%s/%s_s0' % (det, q)], 2)); put('%s_%s_naive_d' % (det, q), f(M['%s/%s_s0_dmap' % (det, q)], 2, True))
        put('%s_%s_d8_map' % (det, q), f(M8['%s/%s_s0' % (det, q)], 2)); put('%s_%s_d8_d' % (det, q), f(M8['%s/%s_s0_dmap' % (det, q)], 2, True))
put('rt_headfp16_map', f(M['rtdetrv2_r18/headfp16_Q3_s0'], 2))
put('rt_headfp16_d', f(M['rtdetrv2_r18/headfp16_Q3_s0'] - M['rtdetrv2_r18/fp32'], 2, True))
put('rt_naive_q3_pairs_small', '{:,}'.format(int(NAIVE['comparisons']['rtdetrv2_r18/Q3_s0']['n_small']['point']))); put('rt_naive_q3_pairs_large', '{:,}'.format(int(NAIVE['comparisons']['rtdetrv2_r18/Q3_s0']['n_large']['point'])))
put('rt_recovery', f(NAIVE['exploratory']['rtdetrv2_r18/b_headfp16']['recovery_share'], 2)); put('rt_recovery_pct', f(100 * NAIVE['exploratory']['rtdetrv2_r18/b_headfp16']['recovery_share'], 0))
put('yolox_best_d', f(M['yolox_s/Q3_s0_dmap'], 2, True)); put('yolox_best_abs', f(abs(M['yolox_s/Q3_s0_dmap']), 2))
put('yolox_best_gap', f(abs(M['yolox_s/Q3_s0_dmap']) - 1.0, 2))
put('retina_best_d', f(M['retinanet_v2/Q3_s0_dmap'], 2, True)); put('retina_best_map', f(M['retinanet_v2/Q3_s0'], 2))
put('retina_q5_map', f(M['retinanet_v2/Q5_s0'], 3)); put('yolox_q5_map', f(M['yolox_s/Q5_s0'], 2))
put('rt_q3_d8_gap', f(abs(M8['rtdetrv2_r18/Q3_s0_dmap']) - 1.0, 2))
c8 = D8['comparisons']['rtdetrv2_r18/Q2_s0']
put('q2_dDECE', ci(c8, 'dDECE', 3)); put('q2_dDECE_point', f(c8['dDECE']['point'], 3, True))
put('q2_dMPIW', ci(c8, 'dMPIW', 2)); put('q2_dMPIW_point', f(c8['dMPIW']['point'], 2, True))
put('q2_DiD', ci(c8, 'DiD', 2)); put('q2_dDECE_post', ci(c8, 'dDECE_post', 3))
put('q2_cov_m', f(c8['cov_coord_m']['point'], 4)); put('q2_cov_r', f(c8['cov_coord_r']['point'], 4))
put('q2_covj_m', f(c8['cov_joint_m']['point'], 3)); put('q2_covj_r', f(c8['cov_joint_r']['point'], 3))
put('q2_pholm_mpiw', f(D8['F5']['iii']['rtdetrv2_r18/Q2_s0']['p_holm'], 4))
put('q2_pholm_f5i', f(D8['F5']['i']['rtdetrv2_r18/Q2_s0']['p_holm'], 2))
put('q2_pholm_hp1', f(D8['H-P1']['configs']['rtdetrv2_r18/Q2_s0']['p_holm'], 1))
put('q2_ci90_dDECE', '[%s, %s]' % (f(c8['dDECE']['ci90'][0], 3, True), f(c8['dDECE']['ci90'][1], 3, True)))
put('q2_ci90_dMPIW', '[%s, %s]' % (f(c8['dMPIW']['ci90'][0], 2, True), f(c8['dMPIW']['ci90'][1], 2, True)))
put('delta_dece', f(D8['TOST']['delta']['rtdetrv2_r18/dDECE'], 1)); put('delta_mpiw', f(D8['TOST']['delta']['rtdetrv2_r18/dMPIW'], 1))
put('rt_q1_vs_q3', ci_raw(D8['exploratory']['rtdetrv2_r18/a_Q1_vs_Q3'], 3))
put('rt_q1_d8_dDECE_point', f(D8['comparisons']['rtdetrv2_r18/Q1_s0']['dDECE']['point'], 3, True)); put('rt_q3_d8_dDECE_point', f(D8['comparisons']['rtdetrv2_r18/Q3_s0']['dDECE']['point'], 3, True))
put('rt_q1_d8_pairs_sl', '{:,}'.format(int(D8['comparisons']['rtdetrv2_r18/Q1_s0']['n_small']['point'] + D8['comparisons']['rtdetrv2_r18/Q1_s0']['n_large']['point'])))
put('rt_q3_d8_pairs_sl', '{:,}'.format(int(D8['comparisons']['rtdetrv2_r18/Q3_s0']['n_small']['point'] + D8['comparisons']['rtdetrv2_r18/Q3_s0']['n_large']['point'])))
put('rt_q3_d8_DiD', ci(D8['comparisons']['rtdetrv2_r18/Q3_s0'], 'DiD', 2))
put('yolox_rebuild', ci_raw(NAIVE['exploratory']['yolox_s/d_rebuild']))
put('rt_naive_headfp16_dece', ci_raw(NAIVE['exploratory']['rtdetrv2_r18/b_headfp16']))
put('fp16_negctl_max_abs_dDECE', f(max(abs(NAIVE['comparisons'][d + '/fp16']['dDECE']['point']) for d in ('yolox_s', 'rtdetrv2_r18', 'retinanet_v2')), 3))
put('fp16_negctl_max_abs_dMPIW', f(max(abs(NAIVE['comparisons'][d + '/fp16']['dMPIW']['point']) for d in ('yolox_s', 'rtdetrv2_r18', 'retinanet_v2')), 3))
put('E_naive', str(len(NAIVE['E']))); put('E_d8', ', '.join({'rtdetrv2_r18': 'RT-DETRv2-R18', 'yolox_s': 'YOLOX-S', 'retinanet_v2': 'RetinaNet-v2'}[e.split('/')[0]] + ' ' + e.split('/')[1].split('_')[0] for e in D8['E']))
for det in ('yolox_s', 'retinanet_v2'):
    pts = [NAIVE['comparisons']['%s/%s_s0' % (det, q)]['dDECE']['point'] for q in ('Q1', 'Q2', 'Q3', 'Q4')]
    put(det + '_dece_min', f(min(pts), 2, True)); put(det + '_dece_max', f(max(pts), 2, True))
    mp = [NAIVE['comparisons']['%s/%s_s0' % (det, q)]['dMPIW']['point'] for q in ('Q1', 'Q2', 'Q3', 'Q4')]
    put(det + '_mpiw_min', f(min(mp), 1, True)); put(det + '_mpiw_max', f(max(mp), 1, True))
for k in ('H-P1', 'H-P2', 'F5'):
    put('crit_' + k, 'false' if not D8[k]['TRUE'] else 'true')
put('nogo_d8', 'false' if not D8['TOST']['NO_GO'] else 'true'); put('nogo_naive', 'false' if not NAIVE['TOST']['NO_GO'] else 'true')
put('hp2_evaluable_any', 'no' if not any(v['evaluable'] for v in D8['H-P2']['detectors'].values()) else 'yes')


def row_cmp(label, q, D, det):
    c = D['comparisons']['%s/%s_s0' % (det, q)]; dm = D['map']['%s/%s_s0_dmap' % (det, q)]
    return '%s & %s & %s & %s & %s & %s\\\\' % (label, q, f(dm, 2, True), ci(c, 'dDECE', 2), ci(c, 'dMPIW', 1), f(c['cov_coord_m']['point'], 3))


T = [r'\begin{table}[t]\centering\small\caption{COCO val2017 mAP@[.5:.95] (5,000 images) per detector and INT8 configuration, calibration seed 0. Cells give mAP (change versus FP32 in points). Rows labeled naive use naive full-graph PTQ, scored in decision run D7 (D7 only patched the decision script so that collapsed outputs could be scored; it changed no quantization). D8 re-quantized only RT-DETRv2 Q1--Q4 (the Q5 cell of the D8 row is the unchanged naive file). The $|\Delta$mAP$|\le 1.0$ gate is the pre-specified eligibility rule.}\label{tab:map}',
     r'\begin{tabular}{llccccc}\toprule Detector (FP32 mAP) & Recipe & Q1 & Q2 & Q3 & Q4 & Q5\\\midrule']


def mrow(name, det, rec, MM):
    return '%s (%s) & %s & ' % (name, f(M[det + '/fp32'], 1), rec) + ' & '.join(
        '%s (%s)' % (f(MM['%s/%s_s0' % (det, q)], 1), f(MM['%s/%s_s0_dmap' % (det, q)], 1, True)) for q in ('Q1', 'Q2', 'Q3', 'Q4', 'Q5')) + r'\\'


T += [mrow('YOLOX-S', 'yolox_s', 'naive', M), mrow('RT-DETRv2-R18', 'rtdetrv2_r18', 'naive (run D7)', M),
      mrow('RT-DETRv2-R18', 'rtdetrv2_r18', 'D8', M8), mrow('RetinaNet-v2', 'retinanet_v2', 'naive', M), r'\bottomrule\end{tabular}\end{table}']
open(os.path.join(H, 'tables', 'tab_map.tex'), 'w', encoding='utf-8', newline='\n').write('\n'.join(T))
T = [r'\begin{table}[t]\centering\small\caption{Effects versus FP32 of the same detector on the decision split (point estimate and 95\% bootstrap interval). $\Delta$D-ECE in percentage points over matched detection pairs; $\Delta$MPIW in percent over doubly matched ground-truth instances; Cov.\ is the INT8 model coordinate coverage (nominal 0.975 per coordinate). RT-DETRv2 naive rows are computed on collapsed outputs and are shown for completeness only. Omitted rows: RT-DETRv2 naive Q1 and Q4 (mAP 0.00, no paired detections) and all Q5 configurations (Table~\ref{tab:map}), which run their non-quantized layers in FP16. The YOLOX-S and RetinaNet-v2 Q5 outputs contain non-finite values (flagged in the run manifest); RT-DETRv2 Q5 has a defined $\Delta$D-ECE but no doubly matched ground-truth instances, so its $\Delta$MPIW is undefined.}\label{tab:cal}',
     r'\begin{tabular}{llrrrr}\toprule Detector / recipe & Cfg & $\Delta$mAP & $\Delta$D-ECE (pp) & $\Delta$MPIW (\%) & Cov.\\\midrule']
for q in ('Q1', 'Q2', 'Q3', 'Q4'):
    T.append(row_cmp('YOLOX-S / naive', q, NAIVE, 'yolox_s'))
for q in ('Q2', 'Q3'):
    T.append(row_cmp('RT-DETRv2 / naive', q, NAIVE, 'rtdetrv2_r18'))
for q in ('Q1', 'Q2', 'Q3', 'Q4'):
    T.append(row_cmp('RT-DETRv2 / D8', q, D8, 'rtdetrv2_r18'))
for q in ('Q1', 'Q2', 'Q3', 'Q4'):
    T.append(row_cmp('RetinaNet-v2 / naive', q, NAIVE, 'retinanet_v2'))
T.append(r'\bottomrule\end{tabular}\end{table}')
open(os.path.join(H, 'tables', 'tab_cal.tex'), 'w', encoding='utf-8', newline='\n').write('\n'.join(T))
T = [r'\begin{table}[t]\centering\small\caption{Outcome of the frozen decision rule (specification SHA256 prefix %s). Both runs use the same decision script (the D7 copy of the frozen script, which only adds guards for statistics that cannot be computed on collapsed outputs) and identical thresholds; they differ only in the RT-DETRv2 Q1--Q4 files.}\label{tab:crit}' % N['spec_sha'],
     r'\begin{tabular}{>{\raggedright\arraybackslash}p{0.40\linewidth}>{\raggedright\arraybackslash}p{0.24\linewidth}>{\raggedright\arraybackslash}p{0.26\linewidth}}\toprule Criterion & Naive full-graph PTQ (run D7) & D8 (RT-DETRv2 re-quantized)\\\midrule',
     'Eligible set $E$ ($|\\Delta$mAP$|\\le1$) & %s members & %s\\\\' % (N['E_naive'], N['E_d8'])]
for k, lab in (('H-P1', 'H-P1 (calibration loss in $\\ge$3 configs over $\\ge$2 detectors)'), ('H-P2', 'H-P2 (small-object DiD at Q3)'), ('F5', 'F5 (residual after temperature scaling / width)')):
    T.append('%s & %s & %s\\\\' % (lab, 'false' if not NAIVE[k]['TRUE'] else 'true', 'false' if not D8[k]['TRUE'] else 'true'))
T.append('NO\\_GO (TOST equivalence in $\\ge$2 detectors) & %s & %s\\\\' % (N['nogo_naive'], N['nogo_d8']))
T.append('Label & %s & %s\\\\' % (NAIVE['decision'].replace('_', '\\_'), D8['decision'].replace('_', '\\_')))
T.append(r'\bottomrule\end{tabular}\end{table}')
open(os.path.join(H, 'tables', 'tab_crit.tex'), 'w', encoding='utf-8', newline='\n').write('\n'.join(T))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6.2, 3.2)); labs = []; xs = 0
cols = {'naive': '#999999', 'd8': '#1f77b4'}
for det, nm, sets in (('yolox_s', 'YOLOX-S', ('naive',)), ('rtdetrv2_r18', 'RT-DETRv2', ('naive', 'd8')), ('retinanet_v2', 'RetinaNet', ('naive',))):
    for s in sets:
        for i, q in enumerate(('Q1', 'Q2', 'Q3', 'Q4')):
            mm = M if s == 'naive' else M8
            ax.bar(xs + i * 0.9, mm['%s/%s_s0_dmap' % (det, q)], 0.8, color=cols[s], edgecolor='k', linewidth=0.3)
        labs.append((xs + 1.35, nm + ('' if len(sets) == 1 else (' naive' if s == 'naive' else ' D8')))); xs += 4.5
ax.axhspan(-1, 1, color='green', alpha=0.25, label=r'$|\Delta\mathrm{mAP}| \leq 1.0$')
ax.set_xticks([a for a, b in labs]); ax.set_xticklabels([b for a, b in labs], fontsize=7)
ax.set_ylabel('mAP change vs FP32 (points)', fontsize=8); ax.axhline(0, color='k', lw=0.5); ax.legend(fontsize=7, loc='lower right')
ax.set_title('Bars left to right within a group: Q1, Q2, Q3, Q4', fontsize=7); fig.tight_layout()
fig.savefig(os.path.join(H, 'figures', 'fig_dmap.png'), dpi=200)

put('fp16_max_abs_dmap', f(max(abs(M[d+'/fp16']-M[d+'/fp32']) for d in ('yolox_s','rtdetrv2_r18','retinanet_v2')), 2))
put('yolox_q4_abs', f(abs(M['yolox_s/Q4_s0_dmap']), 2))
put('rt_q1_d8_abs', f(abs(M8['rtdetrv2_r18/Q1_s0_dmap']), 1))
ENVD = os.path.normpath(os.path.join(SRC, '..'))
LK = json.load(open(os.path.join(ENVD, 'leakage_check.json'))); EV = json.load(open(os.path.join(ENVD, 'env.json')))
put('n_val', '{:,}'.format(LK['n_val_files'])); put('n_sptq', '{:,}'.format(LK['n_sptq_union'])); put('leak_overlap_id', str(LK['check1_imageid_sptq_x_val'])); put('leak_overlap_sha', str(LK['check2_sha256_sptq_x_val']))
put('split_half', '{:,}'.format(LK['check3_splits']['split_100.json']['cal'])); put('split_inter', str(LK['check3_splits']['split_100.json']['intersection']))
put('n_eval', '{:,}'.format(LK['check3_splits']['split_100.json']['cal'] + LK['check3_splits']['split_100.json']['test'])) if 'test' in LK['check3_splits']['split_100.json'] else put('n_eval', '{:,}'.format(2 * LK['check3_splits']['split_100.json']['cal']))
put('v_trt', EV['versions']['tensorrt']); put('v_ort', EV['versions']['onnxruntime']); put('v_torch', EV['versions']['torch'].split('+')[0]); put('v_modelopt', EV['versions']['modelopt'])
put('gpu_name', EV['nvidia_smi'].split(',')[0])
json.dump(N, open(os.path.join(H, 'metrics.json'), 'w', encoding='utf-8', newline='\n'), indent=1, ensure_ascii=False)
print(len(N), 'metrics; decision_d8.json sha256', hashlib.sha256(open(os.path.join(SRC, 'decision_d8.json'), 'rb').read()).hexdigest())
print('decision.json sha256', hashlib.sha256(open(os.path.join(SRC, 'decision.json'), 'rb').read()).hexdigest())
