set -e
R=./raw
O=<WORKDIR>/raw_d8
rm -rf $O; mkdir -p $O
for d in $R/*/; do n=$(basename $d); mkdir -p $O/$n; for f in $d*.npz; do ln -s $f $O/$n/$(basename $f); done; done
for q in Q1 Q2 Q3 Q4; do rm $O/rtdetrv2_r18/${q}_s0.npz; ln -s $R/rtdetrv2_r18/${q}_s0_d8.npz $O/rtdetrv2_r18/${q}_s0.npz; done
ls -l $O/rtdetrv2_r18 | awk '{print $9,$10,$11}'
