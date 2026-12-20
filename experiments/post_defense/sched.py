"""Run every post-defense task on one GPU slice: up to 3 heavy (ResNet18) and 5 light tasks at once."""

import subprocess
import sys
import time
from pathlib import Path

FUT = Path(__file__).resolve().parent
DONE, LOGS = FUT / "done", FUT / "logs"
DONE.mkdir(exist_ok=True)
LOGS.mkdir(exist_ok=True)
LIMITS = {"heavy": 3, "light": 5}
SEEDS = (0, 1, 2)

tasks = []
EXTRA = len(sys.argv) > 1 and sys.argv[1] == "extra"


def add(name, pool, args, deps=()):
    tasks.append({"name": name, "pool": pool, "args": args, "deps": list(deps)})


for s in SEEDS:
    add(f"rgb_s{s}", "heavy", ["train", "resnet18_handcrop", str(s)])
add("extract_frozen", "light", ["extract", "frozen"])
for s in SEEDS:
    add(f"static_repeat_s{s}", "light", ["train", "gru_static_repeat", str(s)])
for exp in ("gru_maxgap0", "gru_maxgap5", "gru_maxgap10", "gru_velocity", "lm_frame_mlp", "lm_transformer"):
    for s in SEEDS:
        add(f"{exp}_s{s}", "light", ["train", exp, str(s)])
for exp in ("frozen_avg", "frozen_gru"):
    for s in SEEDS:
        add(f"{exp}_s{s}", "light", ["train", exp, str(s)], ["extract_frozen"])
for s in SEEDS:
    for run in (f"landmark_gru_s{s}", f"landmark_gru_big_s{s}", f"landmark_gru_no_ls_s{s}", f"landmark_gru_big_no_ls_s{s}"):
        add(f"diag_{run}", "light", ["diag", run, "existing"])
    add(f"diag_static_repeat_s{s}", "light", ["diag", f"gru_static_repeat_s{s}", "future"], [f"static_repeat_s{s}"])
    add(f"trainval_gru_s{s}", "light", ["trainval", f"landmark_gru_s{s}"])
    add(f"trainval_big_s{s}", "light", ["trainval", f"landmark_gru_big_s{s}"])
    add(f"trainval_rgbk_s{s}", "light", ["trainval", f"rgb_resnet18_kaggle_s{s}"])
for s in SEEDS:
    add(f"extract_ft{s}", "heavy", ["extract", f"ft{s}"], [f"rgb_s{s}"])
    add(f"ft_avg_s{s}", "light", ["train", "ft_avg", str(s)], [f"extract_ft{s}"])
    add(f"ft_gru_s{s}", "light", ["train", "ft_gru", str(s)], [f"extract_ft{s}"])

if EXTRA:
    tasks.clear()
    LIMITS["light"] = 2
    for s in SEEDS:
        add(f"static_mix_s{s}", "light", ["train", "gru_static_mix", str(s)])
        add(f"diag_static_mix_s{s}", "light", ["diag", f"gru_static_mix_s{s}", "future"], [f"static_mix_s{s}"])
SCHED_LOG = "sched_extra.log" if EXTRA else "sched.log"
running, failed = {}, set()


def log(message):
    with open(LOGS / SCHED_LOG, "a", encoding="utf-8") as stream:
        stream.write(time.strftime("%H:%M:%S ") + message + "\n")


log(f"start, {len(tasks)} tasks")
while True:
    for name, (proc, task) in list(running.items()):
        code = proc.poll()
        if code is None:
            continue
        del running[name]
        if code == 0:
            (DONE / name).touch()
            log(f"done {name}")
        else:
            failed.add(name)
            log(f"FAILED {name} code {code}")
    pending = [t for t in tasks if not (DONE / t["name"]).exists() and t["name"] not in running
               and t["name"] not in failed]
    blocked = [t for t in pending if any(d in failed for d in t["deps"])]
    for t in blocked:
        failed.add(t["name"])
        log(f"SKIPPED {t['name']} (dependency failed)")
    pending = [t for t in pending if t not in blocked]
    if not pending and not running:
        break
    for t in pending:
        if any(not (DONE / d).exists() for d in t["deps"]):
            continue
        busy = sum(1 for _, task in running.values() if task["pool"] == t["pool"])
        if busy >= LIMITS[t["pool"]]:
            continue
        out = open(LOGS / f"{t['name']}.log", "a", encoding="utf-8")
        proc = subprocess.Popen([sys.executable, str(FUT / "exp.py"), *t["args"]], stdout=out, stderr=subprocess.STDOUT)
        running[t["name"]] = (proc, t)
        log(f"start {t['name']}")
    time.sleep(15)
log(f"finished, failed: {sorted(failed)}")
