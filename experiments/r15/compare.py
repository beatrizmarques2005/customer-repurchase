"""Select a threshold on inner validation and count decision changes."""
from pathlib import Path
from itertools import product, combinations
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

OUT=Path(__file__).resolve().parent
MODELS=['V45','V69','V83','V87','H12']
GRID=np.arange(5,96)/100

def choose(inner: pd.DataFrame, name: str) -> tuple[float,float]:
    """Pick the lowest threshold maximising pooled validation F1."""
    y=inner.truth.to_numpy()
    positive=inner[name].to_numpy()[:,None]>=GRID
    tp=positive[y==1].sum(axis=0)
    f1=2*tp/(positive.sum(axis=0)+y.sum())
    k=f1.argmax()
    return f1[k], GRID[k]

def differences(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    """Separate corrected errors from new errors relative to the first prediction."""
    return dict(fp_fixed=sum((y==0)&a&~b),fn_fixed=sum((y==1)&~a&b),
                fp_new=sum((y==0)&~a&b),fn_new=sum((y==1)&a&~b))
