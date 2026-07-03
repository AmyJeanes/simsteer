"""Fetch openpilot's driving model and split it for SimSteer.

comma now ships a single combined `driving_supercombo.onnx` (they merged the
old vision + policy models in #38173). SimSteer runs the vision half on
DirectML and the policy half on CPU, because the combined graph won't
initialize on DirectML (5-D attention vs DML's 4-D GEMM limit). So we:

  1. sparse + LFS clone just the model file from openpilot master, then
  2. split it into `driving_vision.onnx` + `driving_policy.onnx`
     (see tools/split_model.py — the cut is verified byte-exact on CPU).

Run from the project root:
    python tools/fetch_model.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from split_model import split  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
OPENPILOT_REPO = "https://github.com/commaai/openpilot.git"
MODELS_SUBPATH = "openpilot/selfdrive/modeld/models"
SUPERCOMBO = "driving_supercombo.onnx"

# What SimSteer loads at runtime — produced by splitting SUPERCOMBO.
WANTED = [
    "driving_vision.onnx",
    "driving_policy.onnx",
]


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> int:
    MODELS_DIR.mkdir(exist_ok=True)
    have = [n for n in WANTED
            if (MODELS_DIR / n).exists() and (MODELS_DIR / n).stat().st_size > 1_000_000]
    if len(have) == len(WANTED):
        print("split models already present (delete models/*.onnx to re-fetch)")
        return 0

    tmp = ROOT / ".openpilot-sparse"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)

    try:
        run(["git", "clone", "--depth=1", "--filter=blob:none", "--sparse",
             "--no-checkout", OPENPILOT_REPO, str(tmp)])
        run(["git", "sparse-checkout", "set", MODELS_SUBPATH], cwd=tmp)
        run(["git", "checkout"], cwd=tmp)
        run(["git", "lfs", "pull", "--include", f"{MODELS_SUBPATH}/{SUPERCOMBO}"], cwd=tmp)

        src = tmp / MODELS_SUBPATH / SUPERCOMBO
        if not src.exists() or src.stat().st_size < 500_000:
            print(f"ERROR: {SUPERCOMBO} not fetched (LFS pull failed?)", file=sys.stderr)
            return 1
        print(f"fetched {SUPERCOMBO} ({src.stat().st_size / 1e6:.1f} MB) — splitting:")
        split(src, MODELS_DIR / "driving_vision.onnx", MODELS_DIR / "driving_policy.onnx")
        return 0
    finally:
        _force_rmtree(tmp)


def _force_rmtree(path: Path) -> None:
    """rmtree that survives Windows' read-only .git pack files."""
    import os
    import stat as _stat
    if not path.exists():
        return
    for p in path.rglob("*"):
        try:
            p.chmod(_stat.S_IWRITE)
        except OSError:
            pass
    shutil.rmtree(path, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
