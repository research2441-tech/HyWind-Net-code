"""Metrics, Diebold-Mariano tests, ramp-hour errors and cross-lag correlation -> results/summary.json"""
import json, glob, numpy as np
from scipy import stats
import config as C
from data_prep import make_sets, load_joint
S, mu, sd = make_sets(); te = S["test"]; Y, last = te["y_raw"], te["last"]

def metrics(y, p):
    y, p = y.ravel(), p.ravel(); e = y - p; k = y >= C.MAPE_FLOOR
    return dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e**2).mean()), R2=1 - (e**2).sum() / ((y - y.mean())**2).sum(),
                MAPE=100 * np.abs(e[k] / y[k]).mean(), MAPE_all=100 * np.abs(e / y).mean(), Bias=(p - y).mean())

def dm(e1, e2, h=24):
    """Two-sided DM test on squared error of the hour-by-hour station mean, Newey-West variance."""
    d = (e1**2).mean(1) - (e2**2).mean(1); n = len(d); z = d - d.mean()
    v = z @ z / n + 2 * sum((1 - k / (h + 1)) * (z[k:] @ z[:-k]) / n for k in range(1, h + 1))
    t = d.mean() / np.sqrt(v / n); return t, 2 * stats.norm.sf(abs(t))

def load(m): return [np.load(f) for f in sorted(glob.glob(str(C.OUT_DIR / "pred" / f"{m}_s*.npy")))]
names = ["Persistence", "ARIMA", "SVR", "CNN", "LSTM", "BiLSTM", "CNN-LSTM", "CNN-BiLSTM", "BiLSTM-Attention", "HyWind-Net"]
R, ens = {}, {}
SINGLE = {"single": "HyWind-Net", "single-LSTM": "LSTM"}
def preds(m): return load(m) if m not in SINGLE else [np.concatenate(z, 1) for z in zip(*[load(f"{SINGLE[m]}@{s}") for s in C.STATIONS])]
for m in names + list(SINGLE):
    P = preds(m)
    if not P: continue
    ens[m] = np.mean([ (Y - p) for p in P], 0); R[m] = {"n_seeds": len(P)}
    for g, c in [("Adrar-Sebaa", [0]), ("Tataouine", [1]), ("Overall", [0, 1])]:
        q = [metrics(Y[:, c], p[:, c]) for p in P]
        R[m][g] = {k: (float(np.mean([a[k] for a in q])), float(np.std([a[k] for a in q], ddof=1)) if len(q) > 1 else 0.) for k in q[0]}
    r = np.abs(Y - last) >= 1.5; R[m]["ramp_MAE"] = float(np.mean([np.abs(Y - p)[r].mean() for p in P])); R[m]["calm_MAE"] = float(np.mean([np.abs(Y - p)[~r].mean() for p in P]))
    J = [json.load(open(f)) for f in glob.glob(str(C.OUT_DIR / f"{m}_s*.json"))]
    if J: R[m]["cost"] = {k: float(np.mean([j[k] for j in J])) for k in ("params", "train_seconds", "latency_ms", "epochs", "best_epoch")}
# seed-matched DM: errors of seed 0 for every model, plus seed-averaged loss differential
def loss(m):
    P = preds(m)
    return np.sqrt(np.mean([(Y - p)**2 for p in P], 0))
H = loss("HyWind-Net"); D = {m: dm(loss(m), H) for m in R if m != "HyWind-Net" and m not in SINGLE}
order = sorted(D, key=lambda m: D[m][1]); run = 0
for i, m in enumerate(order): run = max(run, min(1, D[m][1] * (len(order) - i))); R[m]["DM"] = (float(D[m][0]), float(D[m][1]), float(run))
R["single"]["DM_joint"] = [float(v) for v in dm(loss("single"), H)]; R["single-LSTM"]["DM_joint"] = [float(v) for v in dm(loss("single-LSTM"), loss("LSTM"))]
for l in (0, 1): R["single"][f"DM_{l}"] = [float(v) for v in dm(loss("single")[:, [l]], H[:, [l]])]; R["single-LSTM"][f"DM_{l}"] = [float(v) for v in dm(loss("single-LSTM")[:, [l]], loss("LSTM")[:, [l]])]
R["single"]["DM_LSTM"] = [float(v) for v in dm(loss("single"), loss("single-LSTM"))]
# cross-lag correlation, training years only
idx, X = load_joint(); tr = idx <= C.TRAIN[1]; w = X[tr, :, 0].astype(float); t = idx[tr]
import pandas as pd
df = pd.DataFrame(w, index=t); an = df - df.groupby([t.month, t.hour]).transform("mean"); inc = df.diff().dropna()
lags = list(range(-72, 73)); cc = {}
for k, d in [("raw", df), ("anomaly", an), ("increment", inc)]:
    a, b = d[0].to_numpy(), d[1].to_numpy(); n = len(a)
    # positive lag: Tataouine at t+lag against Adrar at t (Adrar leads)
    cc[k] = [float(np.corrcoef(a[:n - l] if l >= 0 else a[-l:], b[l:] if l >= 0 else b[:n + l])[0, 1]) for l in lags]
json.dump(dict(R=R, n_test=len(Y), ramp_hours=int((np.abs(Y - last) >= 1.5).sum()), mape_excluded=float((Y < C.MAPE_FLOOR).mean()), lags=lags, cc=cc), open(C.OUT_DIR / "summary.json", "w"), indent=1)
if __name__ == "__main__":
    for m in R: print(f"{m:17s}", {g: [round(R[m][g][k][0], 4) for k in ("MAE", "RMSE", "R2", "MAPE")] for g in ("Adrar-Sebaa", "Tataouine", "Overall")}, "+-", round(R[m]["Overall"]["RMSE"][1], 4), "ramp", round(R[m]["ramp_MAE"], 3), "DM", R[m].get("DM"), R[m].get("cost"))
    for k in cc: i = int(np.argmax(np.abs(cc[k]))); print(k, "peak", cc[k][i], "at", lags[i], "lag0", cc[k][72])
