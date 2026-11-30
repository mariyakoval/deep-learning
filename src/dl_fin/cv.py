"""Rolling-origin validation: for each year Y before the test period, train on May 2009 .. Y-1 and validate on Y.
Gives 9 validation years (2011-2019) instead of one 2-year split; the test years are never used."""
import numpy as np, pandas as pd
from scipy import stats
from . import config as C
from .datasets import fit_stats, split_days
from .metrics import score
from .train import fit, predict

YEARS = list(range(2011, 2020))
FOLDS = {y: ((C.SPLITS["train"][0], f"{y - 1}-12-31"), (f"{y}-01-01", f"{y}-12-31")) for y in YEARS}

def rolling_cv(table, features, seeds, arch="cnn", window=20, ch=16, lr=1e-3):
    """Fit one model per (validation year, seed). Returns per-run scores and the predictions for pooling."""
    rows, preds = [], {}
    for y, (tr, va) in FOLDS.items():
        st = fit_stats(table, features, tr)                  # normalisation from the fold's training years only
        days = split_days(table, va)
        y_reg, y_vol = table.loc[days, "regime"].values, table.loc[days, "fwd_rv"].values
        for s in seeds:
            m, hist = fit(table, st, window, ch, lr, s, arch=arch, train=tr, val=va)
            p, pv = predict(m, table, st, va, window)
            rows.append({"year": y, "seed": s, "n_train": len(split_days(table, tr)), "n_val": len(days),
                         "epochs": int(hist.val_loss.idxmin()) + 1, **score(y_reg, p, y_vol, pv)})
            preds[(y, s)] = (p, pv)
    return pd.DataFrame(rows), preds

def paired_by_year(runs_a, runs_b, metric="macro_f1") -> pd.Series:
    """Difference a - b in a metric, averaged over seeds within each year, then mean and 95% t-interval over years.
    Both runs see the same years, so year-to-year difficulty cancels out."""
    d = runs_a.groupby("year")[metric].mean() - runs_b.groupby("year")[metric].mean()
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return pd.Series({"diff": d.mean(), "low": d.mean() - half, "high": d.mean() + half,
                      "years better": int((d > 0).sum()), "years": len(d)})
