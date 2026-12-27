"""Data figures. Every curve is drawn from the saved test predictions or the raw records."""
import json, glob, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as md, matplotlib.colors
import config as C
from data_prep import make_sets, load_joint, load_station
O = C.OUT_DIR / "figures"; O.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 9, "mathtext.fontset": "stix", "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7, "legend.frameon": False, "axes.grid": True, "grid.color": "#e4e4e4", "grid.linewidth": .5, "axes.axisbelow": True})
BL, OR, GR, K = "#1f5f99", "#c8562b", "#6b6b6b", "#222222"; ST = [BL, OR]
def save(f, n): f.tight_layout(); f.savefig(O / n, dpi=300, bbox_inches="tight", pad_inches=.03); plt.close(f)
def lab(a, s): a.set_title(s, loc="left", fontsize=9)
S, mu, sd = make_sets(); te = S["test"]; Y, T = te["y_raw"], te["time"]; idx, X = load_joint()
J = json.load(open(C.OUT_DIR / "summary.json")); R = J["R"]
P = np.load(C.OUT_DIR / "pred" / "HyWind-Net_s0.npy"); E = Y - P

f, ax = plt.subplots(1, 2, figsize=(6.3, 2.4), sharey=True)
for l, a in enumerate(ax):
    for j, (n, c) in enumerate([("WS50M", ST[l]), ("WS10M", GR)]): a.hist(X[:, l, j], np.arange(0, 20.5, .5), density=True, histtype="stepfilled" if j == 0 else "step", color=c, alpha=.55 if j == 0 else 1, lw=1.2, label=n)
    lab(a, f"({'ab'[l]}) {C.STATIONS[l]}"); a.set_xlabel("Wind speed (m/s)"); a.legend()
ax[0].set_ylabel("Probability density"); save(f, "fig06.png")

f, ax = plt.subplots(1, 4, figsize=(6.5, 2.5))
for j, (a, u) in enumerate(zip(ax, ["m/s", "m/s", "°C", "kPa"])):
    b = a.boxplot([X[:, 0, j], X[:, 1, j]], widths=.55, patch_artist=True, flierprops=dict(marker=".", ms=1.5, mec=GR, alpha=.3), medianprops=dict(color=K))
    for p, c in zip(b["boxes"], ST): p.set(facecolor=c, alpha=.6)
    a.set_xticks([1, 2], ["Adrar", "Tataouine"], fontsize=7.5); lab(a, f"{C.FEATURES[j]} ({u})")
save(f, "fig07.png")

f, a = plt.subplots(figsize=(6.3, 1.9))
for l, s in enumerate(C.STATIONS): d = load_station(s); a.barh(l, d.index[-1] - d.index[0], left=d.index[0], height=.38, color=ST[l], alpha=.35); a.text(pd.Timestamp("2012-11-15"), l, s, ha="right", va="center")
for (p, q), n, c in [(C.TRAIN, "Training", BL), (C.VAL, "Validation", "#b88a1a"), (C.TEST, "Test", OR)]:
    p, q = pd.Timestamp(p), pd.Timestamp(q); a.barh(-1, q - p, left=p, height=.45, color=c, alpha=.85); a.text(p + (q - p) / 2, -1, n, ha="center", va="center", color="w", fontsize=8)
a.axvspan(pd.Timestamp(C.TRAIN[0]), pd.Timestamp(C.TEST[1]), color="#eeeeee", zorder=0); a.text(pd.Timestamp("2012-11-15"), -1, "Common period", ha="right", va="center")
a.set_yticks([]); a.spines["left"].set_visible(False); a.xaxis.set_major_locator(md.YearLocator()); a.set_xlim(pd.Timestamp("2013-01-01"), pd.Timestamp("2023-01-15")); save(f, "fig08.png")

f, a = plt.subplots(figsize=(5.4, 2.7))
for i, q in enumerate(sorted(glob.glob(str(C.OUT_DIR / "HyWind-Net_s*.json")))):
    j = json.load(open(q)); h = np.array(j["history"]); e = np.arange(1, len(h) + 1)
    a.plot(e, h[:, 0], color=BL, lw=1.3, alpha=1 - .3 * i, label="Training" if i == 0 else None); a.plot(e, h[:, 1], color=OR, lw=1.3, alpha=1 - .3 * i, label="Validation" if i == 0 else None)
    a.plot(j["best_epoch"], h[j["best_epoch"] - 1, 1], "o", ms=4, color=K, label="Restored epoch" if i == 0 else None)
a.set(xlabel="Epoch", ylabel="MSE (standardised units)", yscale="log"); a.legend(); save(f, "fig09.png")

def trace(a, l, t0, days):
    k = (T >= t0) & (T < t0 + pd.Timedelta(days=days)); a.plot(T[k], Y[k, l], color=K, lw=1, marker=".", ms=2.5, label="Observed"); a.plot(T[k], P[k, l], color=ST[l], lw=1, label="HyWind-Net")
    a.xaxis.set_major_formatter(md.DateFormatter("%d %b")); a.set_ylabel("WS50M (m/s)")
r = np.abs(Y - te["last"]); f, ax = plt.subplots(2, 1, figsize=(6.4, 3.9)); W = {}
for l, a in enumerate(ax):
    c = T[int(np.argmax(r[:, l]))]; t0 = (c - pd.Timedelta(days=3)).normalize(); trace(a, l, t0, 7); a.axvline(c, color=GR, lw=.7, ls=":"); lab(a, f"({'ab'[l]}) {C.STATIONS[l]}, week of the largest hourly change in 2019"); W[C.STATIONS[l]] = [str(c), float(r[:, l].max()), float(Y[np.argmax(r[:, l]), l]), float(P[np.argmax(r[:, l]), l]), str(t0)]
ax[0].legend(ncol=2, loc="lower right", bbox_to_anchor=(1, .98), borderaxespad=0, fontsize=8); save(f, "fig10.png")

f, ax = plt.subplots(1, 3, figsize=(6.5, 2.3), sharey=True)
for a, (k, n) in zip(ax, [("raw", "(a) Raw series"), ("anomaly", "(b) Mean daily cycle removed"), ("increment", "(c) Hourly increments")]): a.plot(J["lags"], J["cc"][k], color=BL, lw=1.1); a.axhline(0, color=K, lw=.6); a.set_ylim(-.3, .3); a.set_xticks([-72, -36, 0, 36, 72]); lab(a, n); a.set_xlabel("Lag (h)")
ax[0].set_ylabel("Correlation"); save(f, "fig11.png")

A = np.load(C.OUT_DIR / "attention_HyWind-Net_s0.npy"); g = np.arange(24)
f, a = plt.subplots(figsize=(6.4, 2.6)); a.grid(False); k0 = 0; m = a.imshow(A[k0:k0 + 168].T[::-1], aspect="auto", cmap="YlGnBu", interpolation="nearest", norm=matplotlib.colors.LogNorm(1e-4, 1)); a.set_yticks([0, 5, 11, 17, 23], [0, 5, 11, 17, 23]); a.set(xlabel=f"Test sample (hours from {T[k0]:%d %b %Y %H:%M})", ylabel="Hours before origin"); f.colorbar(m, label="Attention weight (log scale)", pad=.01); save(f, "fig12.png")

f, ax = plt.subplots(2, 1, figsize=(6.4, 3.4), sharex=True, sharey=True)
for l, a in enumerate(ax): a.plot(T, E[:, l], color=ST[l], lw=.35); a.axhline(0, color=K, lw=.6); lab(a, f"({'ab'[l]}) {C.STATIONS[l]}"); a.set_ylabel("Residual (m/s)")
ax[1].xaxis.set_major_formatter(md.DateFormatter("%b")); ax[1].set_xlabel("2019"); save(f, "fig13.png")

f, a = plt.subplots(figsize=(4.8, 2.6))
for l in (0, 1): a.hist(E[:, l], np.arange(-3, 3.05, .1), density=True, histtype="step", color=ST[l], lw=1.3, label=C.STATIONS[l])
a.axvline(0, color=K, lw=.6); a.set(xlabel="Residual, observed minus predicted (m/s)", ylabel="Probability density"); a.legend(); save(f, "fig14.png")

f, a = plt.subplots(figsize=(5.2, 2.4)); AA = np.stack([np.load(q).mean(0) for q in sorted(glob.glob(str(C.OUT_DIR / "attention_HyWind-Net_s*.npy")))])
for i, w in enumerate(AA): a.plot(23 - g, w, color=GR, lw=.7, label="Single seeds" if i == 0 else None)
a.plot(23 - g, AA.mean(0), color=BL, lw=1.6, marker="o", ms=3, label="Mean"); a.axhline(1 / 24, color=OR, ls="--", lw=.9, label="Uniform weight 1/24"); a.set(xlabel="Hours before forecast origin", ylabel="Average weight (log scale)", yscale="log"); a.legend(fontsize=7.5); save(f, "fig15.png")

f, ax = plt.subplots(2, 1, figsize=(6.4, 3.7), sharex=True)
for l, a in enumerate(ax): trace(a, l, pd.Timestamp("2019-07-01"), 14); lab(a, f"({'ab'[l]}) {C.STATIONS[l]}")
ax[0].legend(ncol=2, loc="lower right", bbox_to_anchor=(1, .98), borderaxespad=0, fontsize=8); save(f, "fig16.png")

f, ax = plt.subplots(1, 2, figsize=(6.2, 3.0))
for l, a in enumerate(ax): a.scatter(Y[:, l], P[:, l], s=2, color=ST[l], alpha=.25, lw=0, rasterized=True); m = Y.max() + .5; a.plot([0, m], [0, m], color=K, lw=.8); a.set(xlim=(0, m), ylim=(0, m), aspect="equal", xlabel="Observed WS50M (m/s)", ylabel="Predicted WS50M (m/s)"); lab(a, f"({'ab'[l]}) {C.STATIONS[l]}")
save(f, "fig17.png")

n = [m for m in ["Persistence", "ARIMA", "SVR", "CNN", "LSTM", "BiLSTM", "CNN-LSTM", "CNN-BiLSTM", "BiLSTM-Attention", "HyWind-Net"] if m in R]
f, ax = plt.subplots(1, 2, figsize=(6.5, 3.1), sharey=True); y = np.arange(len(n))[::-1]
for a, k in zip(ax, ["MAE", "RMSE"]):
    for l, s in enumerate(C.STATIONS):
        v = np.array([R[m][s][k] for m in n]); a.errorbar(v[:, 0], y + (.16 - .32 * l), xerr=v[:, 1], fmt="os"[l], ms=4.5, color=ST[l], lw=1, label=s)
        for q, yy in zip(v[:, 0], y): a.text(q + .015, yy + (.16 - .32 * l), f"{q:.3f}", fontsize=6.5, va="center")
    a.set_xlabel(f"{k} (m/s)"); a.set_xlim(.2 if k == "MAE" else .3, .62 if k == "MAE" else .84)
ax[0].set_yticks(y, n); ax[0].legend(loc="lower right", fontsize=7.5); save(f, "fig18.png")
q = np.abs(E); print(json.dumps(dict(ramp=W, within05=[(q[:, l] <= .5).mean() for l in (0, 1)], within1=[(q[:, l] <= 1).mean() for l in (0, 1)], emin=E.min(0).tolist(), emax=E.max(0).tolist(), bias=E.mean(0).tolist(), skew=[float(pd.Series(E[:, l]).skew()) for l in (0, 1)], kurt=[float(pd.Series(E[:, l]).kurt()) for l in (0, 1)], acf1=[float(pd.Series(E[:, l]).autocorr(1)) for l in (0, 1)], acf24=[float(pd.Series(E[:, l]).autocorr(24)) for l in (0, 1)], att=AA.mean(0)[::-1].round(4).tolist(), ws_mean=X.mean((0))[:, 0].tolist(), diurnal=[[int(np.argmax([X[idx.hour == h, l, 0].mean() for h in range(24)])), int(np.argmin([X[idx.hour == h, l, 0].mean() for h in range(24)]))] for l in (0, 1)]), indent=1, default=float))
