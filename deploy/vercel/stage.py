"""Stage a lean Vercel deployment bundle into build/vercel.

Why staging instead of deploying the repo root: Vercel would install the root
requirements.txt (which pulls the torch training stack, far over the 250 MB
function limit) and auto-build every api/*.py as its own function. The staged
bundle contains only what serving needs: the app packages, the static frontend,
a serve-only requirements.txt, and the single-function Vercel config.

Usage (from the repo root):
    python deploy/vercel/stage.py
    cd build/vercel && vercel deploy --prod
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build" / "vercel"


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    for pkg in ["api", "utils", "frontend"]:
        shutil.copytree(
            ROOT / pkg, OUT / pkg,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    here = ROOT / "deploy" / "vercel"
    shutil.copy2(here / "index.py", OUT / "index.py")
    shutil.copy2(here / "vercel.json", OUT / "vercel.json")
    shutil.copy2(ROOT / "requirements-serve.txt", OUT / "requirements.txt")

    print(f"Staged lean deployment -> {OUT}")


if __name__ == "__main__":
    main()
