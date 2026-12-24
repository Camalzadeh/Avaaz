import base64
import io
import json
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
smoke = len(sys.argv) > 1 and sys.argv[1] == "smoke"
template = (HERE / "runner_template.py").read_text(encoding="utf-8")
exp_b64 = base64.b64encode((HERE / "exp.py").read_bytes()).decode("ascii")
buffer = io.BytesIO()
with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
    for path in sorted((HERE / "cv").glob("*.csv")):
        tar.add(path, arcname=path.name)
cv_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")


def t(exp, proto, fold, needs=(), env=None):
    extra = {"SPLIT_FILE": f"data/splits/cv/{proto}{fold}.csv", "RUN_PREFIX": f"cv_{proto}{fold}_", **(env or {})}
    return {"name": f"cv_{proto}{fold}_{exp}", "args": ["train", exp, "0"], "needs": list(needs), "env": extra}


def rgb_lanes(exp):
    rgb_env = {}
    order = [(p, f) for f in range(5) for p in ("grp", "rnd")]
    return [[t(exp, p, f, needs=["cache"], env=rgb_env) for p, f in order[lane::2]] for lane in range(2)]


def lm_lanes():
    order = [(e, p, f) for f in range(5) for p in ("grp", "rnd") for e in ("gru_base", "lm_transformer")]
    return [[t(e, p, f) for e, p, f in order[lane::3]] for lane in range(3)]


SETS = [
    ("a", [{"name": "cache", "args": ["cache"], "needs": [], "env": {}}], rgb_lanes("resnet18_handcrop"),
     {"RGB_WORKERS": "3", "LM_WORKERS": "1", "CACHE_PROCS": "4"}),
    ("c", [{"name": "cache", "args": ["cache"], "needs": [], "env": {}}], rgb_lanes("resnet18_full"),
     {"RGB_WORKERS": "3", "LM_WORKERS": "1", "CACHE_PROCS": "4"}),
    ("b", [], lm_lanes(), {"LM_WORKERS": "1"}),
]
for key, pre, lanes, env in SETS:
    folder = HERE / f"kernel_{key}"
    folder.mkdir(exist_ok=True)
    code = (template.replace("__SMOKE__", repr(smoke)).replace("__PRE__", repr(pre))
            .replace("__LANES__", repr(lanes)).replace("__ENV__", repr(env))
            .replace("__EXP_B64__", repr(exp_b64)).replace("__CV_B64__", repr(cv_b64)))
    (folder / "run.py").write_text(code, encoding="utf-8")
    meta = {
        "id": f"jamalzade/avaaz-cv-{key}",
        "title": f"avaaz-cv-{key}",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": ["aykhannazimzada/azsl-dataset", "jamalzade/avaaz-post-defense-pkg"],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(key, len(code), "chars", sum(len(lane) for lane in lanes), "tasks", "smoke" if smoke else "full")
