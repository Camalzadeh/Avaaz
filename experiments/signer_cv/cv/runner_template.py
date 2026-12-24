"""Avaaz signer-grouped vs near-dup-grouped 5-fold CV on Kaggle (train+val pool only; test rows are never loaded)."""

import base64
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import unicodedata
from pathlib import Path

START = time.time()
SMOKE = __SMOKE__
PRE = __PRE__
LANES = __LANES__
ENV = __ENV__
EXP_PY = base64.b64decode(__EXP_B64__).decode("utf-8")
CV_TGZ = base64.b64decode(__CV_B64__)
STOP_LAUNCH, HARD_STOP = 10.0 * 3600, 11.2 * 3600

IN, TMP, OUT = Path("/kaggle/input"), Path("/tmp/avaaz"), Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)
LOGS, DONE = OUT / "logs", OUT / "done"
LOGS.mkdir(exist_ok=True)
DONE.mkdir(exist_ok=True)


def say(message):
    line = time.strftime("%H:%M:%S ") + f"[{(time.time() - START) / 60:6.1f} min] " + message
    print(line, flush=True)
    with open(LOGS / "runner.log", "a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def find(pattern_name, want_dir):
    for depth in range(1, 6):
        for path in IN.glob("/".join(["*"] * depth)):
            if path.name == pattern_name and path.is_dir() == want_dir:
                return path
    return None


def setup():
    marker = find("AVAAZ_PKG", False)
    if marker is None:
        raise SystemExit("package dataset not found under /kaggle/input")
    pkg = marker.parent
    TMP.mkdir(parents=True, exist_ok=True)
    if (pkg / "pkg.tar").is_file():
        with tarfile.open(pkg / "pkg.tar") as tar:
            tar.extractall(TMP)
    else:
        landmarks = Path("root/data/landmarks/kaggle")
        shutil.copytree(pkg / "pkg", TMP, dirs_exist_ok=True,
                        ignore=lambda folder, names: names if Path(folder).as_posix().endswith(landmarks.as_posix()) else [])
        target = TMP / landmarks
        if target.is_dir() and not any(target.iterdir()):
            target.rmdir()
        if not target.exists():
            target.symlink_to(pkg / "pkg" / landmarks)
    say(f"package from {pkg}: {sorted(p.name for p in TMP.iterdir())}")
    (TMP / "exp.py").write_text(EXP_PY, encoding="utf-8")
    hub = Path("/tmp/torch/hub/checkpoints")
    hub.mkdir(parents=True, exist_ok=True)
    shutil.copy(next(pkg.rglob("resnet18-f37072fd.pth")), hub / "resnet18-f37072fd.pth")
    import io

    cv_dir = TMP / "root" / "data" / "splits" / "cv"
    cv_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(CV_TGZ), mode="r:gz") as tar:
        tar.extractall(cv_dir)
    say(f"cv splits: {sorted(p.name for p in cv_dir.iterdir())}")

    raw = find("AzSL Dataset", True)
    if raw is None:
        raise SystemExit("AzSL Dataset folder not found under /kaggle/input")
    link_root = TMP / "root" / "data" / "raw" / "AzSL Dataset"
    count = 0
    for path in raw.rglob("*"):
        if path.is_file():
            relative = unicodedata.normalize("NFC", str(path.relative_to(raw)))
            names = {relative, relative.encode("utf-8").decode("cp437")}
            for name in names:
                target = link_root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    target.symlink_to(path)
            count += 1
    say(f"linked {count} raw files from {raw}")

    import csv

    splits = {}
    with open(TMP / "root/data/splits/kaggle.csv", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            splits[row["sample_id"]] = row["split"]
    missing, checked = [], 0
    with open(TMP / "root/data/processed/manifest.csv", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["source"] == "kaggle" and splits.get(row["sample_id"]) in ("train", "val"):
                checked += 1
                if not (link_root / unicodedata.normalize("NFC", row["path"])).exists():
                    missing.append(row["path"])
    say(f"train/val kaggle files checked {checked}, missing {len(missing)} {missing[:5]}")
    if missing:
        raise SystemExit("raw files missing, stopping before any training")


def run_task(name, args, gpu, extra=None):
    if (DONE / name).exists():
        return True
    env = dict(os.environ, **ENV, AVAAZ_ROOT=str(TMP / "root"), FUT=str(OUT), CACHE="/tmp/avaaz_cache",
               TORCH_HOME="/tmp/torch", CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
    if SMOKE:
        env["SMOKE"] = "1"
    for key, value in (extra or {}).items():
        env[key] = str(START + float(value) * 3600) if key == "DEADLINE_H" else str(value)
    if "DEADLINE_H" in env:
        env["DEADLINE"] = env.pop("DEADLINE_H")
    began = time.time()
    say(f"start {name} on gpu {gpu}: {' '.join(args)}")
    with open(LOGS / f"{name}.log", "a", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, str(TMP / "exp.py"), *args], env=env, stdout=log,
                                stderr=subprocess.STDOUT, cwd=str(TMP))
        while proc.poll() is None:
            if time.time() - START > HARD_STOP:
                proc.kill()
                say(f"KILLED {name} (time limit)")
                return False
            time.sleep(10)
    minutes = (time.time() - began) / 60
    if proc.returncode == 0:
        (DONE / name).touch()
        say(f"done {name} in {minutes:.1f} min")
        return True
    tail = (LOGS / f"{name}.log").read_text(encoding="utf-8", errors="replace")[-1500:]
    say(f"FAILED {name} code {proc.returncode} after {minutes:.1f} min\n{tail}")
    return False


def lane(tasks, gpu, status):
    for task in tasks:
        name, args, needs = task["name"], task["args"], task.get("needs", [])
        if any(not status.get(dep, (DONE / dep).exists()) for dep in needs):
            status[name] = False
            say(f"SKIPPED {name} (needs {needs})")
            continue
        if time.time() - START > STOP_LAUNCH:
            status[name] = False
            say(f"SKIPPED {name} (no time left)")
            continue
        status[name] = run_task(name, args, gpu, task.get("env"))


def main():
    say("smoke run" if SMOKE else "full run")
    if shutil.which("nvidia-smi"):
        subprocess.run(["nvidia-smi", "-L"], check=False)
    import torch

    gpus = max(1, torch.cuda.device_count())
    say(f"cuda {torch.cuda.is_available()}, gpus {torch.cuda.device_count()}, cpus {os.cpu_count()}")
    setup()
    status = {}
    for task in PRE:
        status[task["name"]] = run_task(task["name"], task["args"], 0, task.get("env"))
    threads = []
    for index, tasks in enumerate(LANES):
        thread = threading.Thread(target=lane, args=(tasks, index % gpus, status))
        thread.start()
        threads.append(thread)
        time.sleep(5)
    for thread in threads:
        thread.join()
    for path in list(OUT.rglob("latest.pt")):
        path.unlink()
    shutil.rmtree(OUT / "feats", ignore_errors=True)
    shutil.rmtree(OUT / "checkpoints", ignore_errors=True)
    summary = {"smoke": SMOKE, "minutes": (time.time() - START) / 60, "status": status}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    say(f"finished: {sum(status.values())} ok, failed {[k for k, v in status.items() if not v]}")


main()
