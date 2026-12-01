from pathlib import Path
import numpy as np
import pandas as pd
from .config import DATA_DIR, FEATURES, TARGET


def load_splits(data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    result = {}
    for name, filename in (("train", "train.parquet"),
                           ("validation", "validation.parquet"),
                           ("test", "test.parquet")):
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Не найден файл: {path}")
        result[name] = pd.read_parquet(path)
    for name, df in result.items():
        missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
        if missing:
            raise ValueError(f"{name}: отсутствуют столбцы {missing}")
    return result


def arrays(df):
    X = df[FEATURES].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    y = pd.to_numeric(df[TARGET], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(y)
    return X[mask], y[mask]
