"""Persistence, ARIMA and SVR on exactly the same target hours as the networks."""
import json, time, warnings, itertools, numpy as np
import config as C
from data_prep import make_sets, load_joint
warnings.filterwarnings("ignore")
S, mu, sd = make_sets(); te = S["test"]; info = {}
np.save(C.OUT_DIR / "pred" / "Persistence_s0.npy", te["last"]); info["Persistence"] = dict(train_seconds=0., latency_ms=0.)

def arima():
    from statsmodels.tsa.arima.model import ARIMA
    idx, X = load_joint(); j = C.FEATURES.index(C.TARGET); P, orders = [], []; t0 = time.time(); lat = 0
    tr = (idx >= C.TRAIN[0]) & (idx <= C.TRAIN[1]); ts = (idx >= C.TEST[0])
    for l in range(2):
        y = X[tr, l, j].astype(float); best = (np.inf, None)
        for o in itertools.product((1, 2, 3), (0, 1), (0, 1, 2)):
            m = ARIMA(y[-8760:], order=o, trend="c" if o[1] == 0 else "n").fit()       # order search on last training year
            if m.aic < best[0]: best = (m.aic, o)
        fit = ARIMA(y, order=best[1], trend="c" if best[1][1] == 0 else "n").fit(); t1 = time.time()
        P.append(fit.apply(X[ts, l, j].astype(float)).fittedvalues[C.WINDOW:]); lat += time.time() - t1; orders.append(best[1])
    P = np.stack(P, 1); print("ARIMA orders", orders)
    np.save(C.OUT_DIR / "pred" / "ARIMA_s0.npy", P); info["ARIMA"] = dict(train_seconds=time.time() - t0 - lat, latency_ms=lat / len(P) * 1000, orders=orders)

def svr():
    from sklearn.svm import SVR
    f = lambda k: S[k]["x"].reshape(len(S[k]["x"]), -1)
    P, par, t0 = [], [], time.time(); sub = np.arange(0, len(f("train")), 3)
    for l in range(2):
        best = (np.inf,)
        for c, g in itertools.product((1, 10), (1e-3, 3e-3)):           # grid scored on 2018, every third window
            m = SVR(C=c, gamma=g, epsilon=0.05).fit(f("train")[sub], S["train"]["y"][sub, l])
            e = ((m.predict(f("val")) - S["val"]["y"][:, l]) ** 2).mean()
            if e < best[0]: best = (e, c, g)
        m = SVR(C=best[1], gamma=best[2], epsilon=0.05).fit(f("train"), S["train"]["y"][:, l]); par.append(best[1:])
        t1 = time.time(); P.append(m.predict(f("test")) * sd[l] + mu[l]); lat = time.time() - t1
    np.save(C.OUT_DIR / "pred" / "SVR_s0.npy", np.stack(P, 1)); info["SVR"] = dict(train_seconds=time.time() - t0, latency_ms=2 * lat / len(P[0]) * 1000, params=par); print("SVR", par)

arima(); svr(); json.dump(info, open(C.OUT_DIR / "baselines.json", "w"))
