import base64
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
smoke = len(sys.argv) > 1 and sys.argv[1] == "smoke"
template = (HERE / "runner_template.py").read_text(encoding="utf-8")
exp_b64 = base64.b64encode((HERE.parent / "exp.py").read_bytes()).decode("ascii")


def t(name, *args, needs=(), env=None):
    return {"name": name, "args": list(args), "needs": list(needs), "env": env or {}}


A_PRE = [t("cache", "cache")]
A_LANES = [
    [t("rgb_s0", "train", "resnet18_handcrop", "0", needs=["cache"]),
     t("rgb_s2", "train", "resnet18_handcrop", "2", needs=["cache"]),
     t("extract_ft0", "extract", "ft0", needs=["rgb_s0"]),
     t("ft_avg_s0", "train", "ft_avg", "0", needs=["extract_ft0"]),
     t("ft_gru_s0", "train", "ft_gru", "0", needs=["extract_ft0"]),
     t("extract_ft2", "extract", "ft2", needs=["rgb_s2"]),
     t("ft_avg_s2", "train", "ft_avg", "2", needs=["extract_ft2"]),
     t("ft_gru_s2", "train", "ft_gru", "2", needs=["extract_ft2"])],
    [t("rgb_s1", "train", "resnet18_handcrop", "1", needs=["cache"]),
     t("extract_frozen", "extract", "frozen", needs=["cache"]),
     *[t(f"{e}_s{s}", "train", e, str(s), needs=["extract_frozen"]) for e in ("frozen_avg", "frozen_gru") for s in range(3)],
     t("extract_ft1", "extract", "ft1", needs=["rgb_s1"]),
     t("ft_avg_s1", "train", "ft_avg", "1", needs=["extract_ft1"]),
     t("ft_gru_s1", "train", "ft_gru", "1", needs=["extract_ft1"]),
     *[t(f"trainval_rgbk_s{s}", "trainval", f"rgb_resnet18_kaggle_s{s}", needs=["cache"]) for s in range(3)]],
]
A_ENV = {"RGB_WORKERS": "3", "LM_WORKERS": "1", "CACHE_PROCS": "4"}

B_LANES = [
    [*[t(f"gru_maxgap10_s{s}", "train", "gru_maxgap10", str(s)) for s in range(3)],
     t("gru_maxgap5_s2", "train", "gru_maxgap5", "2"),
     t("gru_static_mix_s2", "train", "gru_static_mix", "2"),
     t("diag_static_mix_s2", "diag", "gru_static_mix_s2", "future", needs=["gru_static_mix_s2"])],
    [*[t(f"gru_velocity_s{s}", "train", "gru_velocity", str(s)) for s in range(3)],
     *[t(f"diag_static_repeat_s{s}", "diag", f"gru_static_repeat_s{s}", "future") for s in range(3)]],
    [*[t(f"lm_transformer_s{s}", "train", "lm_transformer", str(s)) for s in range(3)],
     *[t(f"lm_frame_mlp_s{s}", "train", "lm_frame_mlp", str(s)) for s in range(3)],
     *[t(f"diag_lm_transformer_s{s}", "diag", f"lm_transformer_s{s}", "future", needs=[f"lm_transformer_s{s}"]) for s in range(3)],
     *[t(f"diag_lm_frame_mlp_s{s}", "diag", f"lm_frame_mlp_s{s}", "future", needs=[f"lm_frame_mlp_s{s}"]) for s in range(3)]],
]
B_ENV = {"LM_WORKERS": "1"}

SETS = [("a", A_PRE, A_LANES, A_ENV), ("b", [], B_LANES, B_ENV)]
only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
for key, pre, lanes, env in SETS:
    if only and key not in only:
        continue
    folder = HERE / f"kernel_{key}"
    folder.mkdir(exist_ok=True)
    code = (template.replace("__SMOKE__", repr(smoke)).replace("__PRE__", repr(pre))
            .replace("__LANES__", repr(lanes)).replace("__ENV__", repr(env)).replace("__EXP_B64__", repr(exp_b64)))
    (folder / "run.py").write_text(code, encoding="utf-8")
    meta = {
        "id": f"jamalzade/avaaz-gpu-{key}",
        "title": f"avaaz-gpu-{key}",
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
    print(key, len(code), "chars", "smoke" if smoke else "full")
