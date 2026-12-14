"""Reproduce round 15 locally without submitting anything to Kaggle."""
from pathlib import Path
import subprocess
import sys

folder = Path(__file__).resolve().parent
for stage in ['run', 'analyse', 'check', 'prepare']:
    subprocess.run([sys.executable, str(folder / (stage + ".py"))], cwd=folder, check=True)
