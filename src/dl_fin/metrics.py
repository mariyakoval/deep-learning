"""Error metrics: regime classification and volatility regression, plus a block-bootstrap CI."""
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

def score(y_reg, p_reg, y_vol, p_vol) -> dict:
    return {"macro_f1": f1_score(y_reg, p_reg, average="macro", labels=[0, 1, 2], zero_division=0),
            "crisis_recall": recall_score(y_reg, p_reg, labels=[2], average="macro", zero_division=0),
            "accuracy": accuracy_score(y_reg, p_reg),
            "vol_mae": np.mean(np.abs(y_vol - p_vol)),
            "vol_rmse": np.sqrt(np.mean((y_vol - p_vol) ** 2))}

def bootstrap_ci(y_reg, p_reg, y_vol, p_vol, block=20, n_boot=1000, seed=0) -> pd.Series:
    """95% CI half-width of each metric. Resamples blocks of `block` consecutive days,
    because neighbouring days are correlated and a plain bootstrap would be too optimistic."""
    rng, n = np.random.default_rng(seed), len(y_reg)
    starts = np.arange(n - block + 1)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, n // block + 1)])[:n]
        vals.append(score(y_reg[idx], p_reg[idx], y_vol[idx], p_vol[idx]))
    v = pd.DataFrame(vals)
    return (v.quantile(0.975) - v.quantile(0.025)) / 2

def bootstrap_diff(y_reg, y_vol, a, b, block=20, n_boot=1000, seed=0) -> pd.DataFrame:
    """Paired block bootstrap of metric(a) - metric(b) on the same days; a and b are (p_reg, p_vol).
    Returns the observed difference and its 95% interval for each metric."""
    rng, n = np.random.default_rng(seed), len(y_reg)
    starts = np.arange(n - block + 1)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, n // block + 1)])[:n]
        sa, sb = score(y_reg[idx], a[0][idx], y_vol[idx], a[1][idx]), score(y_reg[idx], b[0][idx], y_vol[idx], b[1][idx])
        diffs.append({k: sa[k] - sb[k] for k in sa})
    d = pd.DataFrame(diffs)
    obs = pd.Series(score(y_reg, *a[:1], y_vol, a[1])) - pd.Series(score(y_reg, *b[:1], y_vol, b[1]))
    return pd.DataFrame({"diff": obs, "low": d.quantile(0.025), "high": d.quantile(0.975)})
