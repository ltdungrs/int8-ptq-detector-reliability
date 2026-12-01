# -*- coding: utf-8 -*-
"""GPU_LOCK helper for the shared GTX 1660Ti (append-only on ORCH_STATUS.txt).
usage: gpu_lock.py status | acquire [--no-cpu-check: smoke tests only, never timing] | release
acquire exits 3 if another topic holds the lock or a non-graphics GPU process / busy CPU is seen."""
import datetime, re, subprocess, sys

ORCH = r"ORCH_STATUS.txt"
ME = "H30"
PAT = re.compile(r"^(?:\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?\S*\s+)?GPU_(UN)?LOCK:\s+(\S+)\s*(.*)$")


def holders():
    state = {}
    with open(ORCH, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = PAT.match(line.strip())
            if not m:
                continue
            un, topic, rest = m.group(1), m.group(2), m.group(3).lower()
            if topic.startswith("<"):
                continue
            state[topic] = not (un or rest.startswith("release"))
    return {t for t, held in state.items() if held}


def compute_procs():
    out = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    procs = []
    sect = False
    for line in out.splitlines():
        if "Processes:" in line:
            sect = True
            continue
        if sect and re.search(r"\s(C|G|C\+G)\s", line):
            parts = line.split()
            typ = parts[5] if len(parts) > 5 else ""
            if typ == "C":
                procs.append(line.strip())
    return procs


def cpu_load():
    ps = ("Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average | "
          "Select-Object -ExpandProperty Average")
    vals = []
    for _ in range(3):
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
        try:
            vals.append(float(r.stdout.strip()))
        except ValueError:
            pass
    return vals


def now():
    return datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S%z")


def append(line):
    with open(ORCH, "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


cmd = sys.argv[1]
others = sorted(holders() - {ME})
if cmd == "status":
    print("holders", sorted(holders()), "compute_procs", compute_procs(), "cpu_load", cpu_load())
elif cmd == "acquire":
    cp, cl = compute_procs(), cpu_load()
    print("others", others, "compute_procs", cp, "cpu_load", cl)
    busy = bool(cl) and min(cl) > 25 and "--no-cpu-check" not in sys.argv
    if others or cp or busy:
        print("LOCK_NOT_ACQUIRED")
        sys.exit(3)
    if ME not in holders():
        append("%s GPU_LOCK: %s acquire %s" % (now()[:16], ME, now()))
    print("LOCK_ACQUIRED", now())
elif cmd == "release":
    if ME in holders():
        t = now()
        append("%s GPU_LOCK: %s release %s" % (t[:16], ME, t))
        append("%s GPU_UNLOCK: %s %s" % (t[:16], ME, t))
    print("LOCK_RELEASED", now())
