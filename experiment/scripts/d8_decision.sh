cd .
date; sha256sum scripts/h30_decision_d7.py
nice -n 19 ~/h30/venv/bin/python scripts/h30_decision_d7.py --raw <WORKDIR>/raw_d8 --ann <DATASETS>/COCO/annotations/instances_val2017.json --splits splits --out metrics/decision_d8.json
echo rc=$?; date
