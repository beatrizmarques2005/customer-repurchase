"""Reproduce the R18 fits, metrics and submission files locally, without uploading."""
import subprocess
import sys
from pathlib import Path

folder = Path(__file__).resolve().parent
for script in ("commercial.py", "evaluate_history.py", "check_commercial.py"):
    subprocess.run([sys.executable, str(folder / script)], cwd=folder, check=True)
