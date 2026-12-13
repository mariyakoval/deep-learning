# Paste each "# %%" block into a NEW cell at the END of milestone2.ipynb
# (after section 6). They reuse variables that already exist in the notebook:
#   table, st, runs, R0, SEEDS, TEST_SEEDS, FIG, REGIMES, fit, predict, fit_stats,
#   split_days, cv_runs, pooled, test_table, va_days, y_va, v_va, persistence
# NOTE: written against your notebook's code, not executed (the dl_fin package was not available).

# %% 1. LEARNING CURVES: selected GRU (X1) next to the CNN reference, 5 seeds
# Same seeds as the test models (TEST_SEEDS), so the curves belong to the models in Table 6.
import numpy as np, pandas as pd, matplotlib.pyplot as plt

_, gru_feats, _ = runs["X1"]
st_gru = fit_stats(table, gru_feats)

hist_gru, hist_cnn = {}, {}
for s in TEST_SEEDS:
    _, hist_gru[s] = fit(table, st_gru, R0["window"], R0["ch"], R0["lr"], s, arch="gru")
    _, hist_cnn[s] = fit(table, st,     R0["window"], R0["ch"], R0["lr"], s, arch="cnn")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, hists, title in [(axes[0], hist_gru, "GRU (selected), 1,732 params"),
                         (axes[1], hist_cnn, "1D CNN (reference), 4,356 params")]:
    for s, h in hists.items():
        ep = np.arange(1, len(h) + 1)
        ax.plot(ep, h.train_loss, color="tab:blue",   alpha=0.7, label="train" if s == 0 else None)
        ax.plot(ep, h.val_loss,   color="tab:orange", alpha=0.7, label="validation" if s == 0 else None)
        ax.plot(h.val_loss.idxmin() + 1, h.val_loss.min(), "k.", label="kept epoch" if s == 0 else None)
    ax.set_title(title); ax.set_xlabel("epoch"); ax.legend(fontsize=8)
axes[0].set_ylabel("loss (CE + MSE)")
fig.tight_layout(); fig.savefig(FIG / "m2_learning_curves_gru_vs_cnn.png", dpi=200)

# numbers for the caption
for name, hists in [("GRU", hist_gru), ("CNN", hist_cnn)]:
    kept = [h.val_loss.idxmin() + 1 for h in hists.values()]
    gap = [h.val_loss.min() - h.train_loss[h.val_loss.idxmin()] for h in hists.values()]
    print(f"{name}: kept epochs {kept}, train-val gap at kept epoch {np.round(gap, 2)}")


# %% 2a. 9-YEAR ROLLING VALIDATION, per year: add the GRU (X1), which the slide is missing
labels = {"R0": "CNN (R0)", "X1": "GRU (X1), selected",
          "X2": "CNN + sentiment (X2)", "X3": "CNN + news embedding (X3)"}
colors = {"R0": "tab:blue", "X1": "tab:red", "X2": "tab:orange", "X3": "tab:green"}

fig, ax = plt.subplots(figsize=(7, 4))
for k, rid in enumerate(labels):
    g = cv_runs[rid].groupby("year").macro_f1
    ax.errorbar(g.mean().index + 0.07 * (k - 1.5), g.mean(), yerr=g.std(), marker="o", capsize=3,
                lw=2.6 if rid == "X1" else 1.2, color=colors[rid], label=labels[rid])
ax.set_xlabel("validation year"); ax.set_ylabel("macro-F1 (mean ± std, 3 seeds)")
ax.set_title("Rolling-origin validation 2011-2019"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "m2_rolling_cv_with_gru.png", dpi=200)

# %% 2b. 9-YEAR POOLED VALIDATION macro-F1 (what the selection rule uses), clear model names
order = ["X1", "R0", "X2", "X4", "X3"]
names = {"X1": "GRU (selected)", "R0": "CNN", "X2": "CNN + sentiment",
         "X4": "CNN + macro changes", "X3": "CNN + news embedding"}
vals = pooled.loc[order, "macro_f1 mean"].astype(float)
errs = pooled.loc[order, "macro_f1 std"].astype(float)

fig, ax = plt.subplots(figsize=(6.5, 3.2))
bars = ax.barh([names[o] for o in order][::-1], vals[::-1], xerr=errs[::-1], capsize=3,
               color=["tab:red" if o == "X1" else "#4a5568" for o in order][::-1])
for b, v in zip(bars, vals[::-1]):
    ax.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
ax.set_xlim(0, 0.7); ax.set_xlabel("macro-F1, pooled 2011-2019 (mean ± std over 3 seeds)")
ax.set_title("Validation: GRU is highest, CNN is a close second")
fig.tight_layout(); fig.savefig(FIG / "m2_val_pooled_macro_f1.png", dpi=200)

# %% 3. ERROR ANALYSIS FOR THE SELECTED GRU (validation 2018-2019, seed 0)
# Replaces the CNN (R0) error analysis. Re-check every number on the slide/poster against this output.
from sklearn.metrics import classification_report, confusion_matrix

m_g, _ = fit(table, st_gru, R0["window"], R0["ch"], R0["lr"], 0, arch="gru")
p_g, pv_g, prob_g = predict(m_g, table, st_gru, "val", R0["window"], proba=True)

print(classification_report(y_va, p_g, target_names=REGIMES, digits=3))
cm = confusion_matrix(y_va, p_g, labels=[0, 1, 2])
n_calls, n_true = int((p_g == 2).sum()), int(((p_g == 2) & (y_va == 2)).sum())
print(f"crisis calls: {n_calls}, true crises among them: {n_true}  -> precision {n_true / max(n_calls, 1):.2f}")

past = persistence(table, va_days)[0]
changed = past != y_va
print(pd.DataFrame({"days": [(~changed).sum(), changed.sum()],
                    "GRU accuracy": [(p_g == y_va)[~changed].mean(), (p_g == y_va)[changed].mean()]},
                   index=["regime same as last 5 days", "regime changes"]).round(3))

lag_corr = [np.corrcoef(np.log(pv_g[k:]), np.log(v_va[:len(v_va) - k]))[0, 1] for k in range(8)]
print("corr(log GRU vol at t, log actual vol at t-k):", dict(zip(range(8), np.round(lag_corr, 3))))

wrong = p_g != y_va
conf = prob_g.max(1)
mistakes = pd.DataFrame({"date": va_days.date, "true": [REGIMES[i] for i in y_va],
                         "predicted": [REGIMES[i] for i in p_g], "confidence": conf.round(3),
                         "fwd_rv": v_va.round(3), "last 5 days vol": table.loc[va_days, "rv_5"].values.round(3),
                         "GRU vol": pv_g.round(3)})[wrong].sort_values("confidence", ascending=False).head(12)
print(mistakes)

fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), gridspec_kw={"width_ratios": [1, 2.6]})
axes[0].imshow(cm, cmap="Blues")
for i in range(3):
    for j in range(3):
        axes[0].text(j, i, cm[i, j], ha="center", va="center")
axes[0].set_xticks(range(3), REGIMES); axes[0].set_yticks(range(3), REGIMES)
axes[0].set_xlabel("predicted"); axes[0].set_ylabel("true"); axes[0].set_title("GRU: validation confusion matrix")
axes[1].plot(va_days, v_va, color="k", lw=0.8, label="actual")
axes[1].plot(va_days, pv_g, color="tab:red", lw=0.9, label="GRU")
axes[1].plot(va_days, table.loc[va_days, "rv_5"], color="tab:blue", lw=0.6, alpha=0.7, label="persistence")
axes[1].scatter(va_days[wrong], v_va[wrong], s=6, color="tab:red", zorder=3, label="regime wrong")
axes[1].set_yscale("log"); axes[1].tick_params(axis="x", labelrotation=30); axes[1].legend(fontsize=8)
axes[1].set_title("GRU, validation: next-5-day vol and regime errors")
fig.tight_layout(); fig.savefig(FIG / "m2_error_analysis_gru.png", dpi=200)

# %% 4. TEST-SET BARS (same numbers as Table 6) with the selected GRU highlighted, CNN labelled as reference
rows = ["trivial: majority", "M1 baseline: persistence", "M1 model (R0)", "best M2 (X1)"]
nice = ["Majority", "Persistence", "CNN (reference)", "GRU (selected)"]
f1  = test_table.loc[rows, "macro_f1"].astype(float).values
rec = test_table.loc[rows, "crisis_recall"].astype(float).values
f1_sd  = [0, 0, float(test_table.loc["M1 model (R0) std", "macro_f1"]), float(test_table.loc["best M2 (X1) std", "macro_f1"])]
rec_sd = [0, 0, float(test_table.loc["M1 model (R0) std", "crisis_recall"]), float(test_table.loc["best M2 (X1) std", "crisis_recall"])]

x, w = np.arange(4), 0.38
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.bar(x - w / 2, f1,  w, yerr=f1_sd,  capsize=3, color="#4a5568", label="Macro-F1")
ax.bar(x + w / 2, rec, w, yerr=rec_sd, capsize=3, color="#e0483a", label="Crisis recall")
ax.patches[3].set_edgecolor("gold"); ax.patches[3].set_linewidth(2.5)      # GRU macro-F1 bar
ax.patches[7].set_edgecolor("gold"); ax.patches[7].set_linewidth(2.5)      # GRU crisis-recall bar
ax.set_xticks(x, nice); ax.set_ylim(0, 0.9); ax.legend(loc="upper left")
ax.set_title("Test 2020-2023 (1,001 days): GRU chosen on validation, CNN shown as reference")
fig.tight_layout(); fig.savefig(FIG / "m2_test_bars_gru_selected.png", dpi=200)
