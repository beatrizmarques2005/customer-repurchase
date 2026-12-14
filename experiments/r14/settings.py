"""Load the frozen HGB settings and project pipeline."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
BASE = ROOT
sys.path.insert(0,str(BASE))
from src.data import purchases
from src.preprocessing import clean_training_rows
from src.models import make_pipeline
from src.train import task_data
from src.evaluate import splitter

TASK='classification'
REPORTS={'V45':'r4-hgb-42-min50','V69':'r9-hgb-feat85','V83':'r11-joint-hgb',
         'V87':'r11-joint-hgb-hist','H12':'r12-hgb-historico-pos'}
