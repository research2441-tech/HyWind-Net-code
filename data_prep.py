"""Loading, gap handling, chronological split, scaling and windowing."""
import numpy as np, pandas as pd
import config as C

def load_station(name):
    d = pd.read_csv(C.DATA_DIR / C.FILES[name])
    d.columns = ["time", "WS50M", "T2M", "PS", "WS10M"]
    d["time"] = pd.to_datetime(d["time"], format="%d/%m/%Y %H:%M")
    d = d.set_index("time").sort_index()
    return d[~d.index.duplicated()][C.FEATURES]

def load_joint():
    """Tensor (time, station, feature) on the common hourly axis, 2015-2019."""
    idx = pd.date_range(C.TRAIN[0], C.TEST[1], freq="h")
    parts = []
    for s in C.STATIONS:
        d = load_station(s).reindex(idx)
        n_missing = int(d.isna().sum().sum())
        # interpolation is applied inside each split, so no value crosses a boundary
        blocks = [d.loc[a:b].interpolate("time", limit_area="inside").ffill()
                  for a, b in (C.TRAIN, C.VAL, C.TEST)]
        parts.append(pd.concat(blocks).to_numpy()[:, None, :])
        print(f"{s}: {n_missing} missing values on the common axis")
    return idx, np.concatenate(parts, 1).astype("float32")

def make_sets(stations=None):
    """Windows end at hour t; the target is WS50M at t + HORIZON.
    A sample belongs to the split that contains its target hour, and its window
    is also kept inside that split."""
    idx, X = load_joint()
    if stations is not None:
        X = X[:, [C.STATIONS.index(s) for s in stations]]
    pos = {k: (idx.get_loc(a), idx.get_loc(b)) for k, (a, b) in
           dict(train=C.TRAIN, val=C.VAL, test=C.TEST).items()}
    a, b = pos["train"]
    mu, sd = X[a:b + 1].mean(0), X[a:b + 1].std(0)      # training years only
    Z = (X - mu) / sd
    j = C.FEATURES.index(C.TARGET)
    out = {}
    for k, (a, b) in pos.items():
        t = np.arange(a + C.WINDOW + C.HORIZON - 1, b + 1)   # target positions
        W = np.stack([Z[t - C.HORIZON - C.WINDOW + 1 + i] for i in range(C.WINDOW)], 1)
        out[k] = dict(x=W, y=Z[t, :, j], y_raw=X[t, :, j], last=X[t - C.HORIZON, :, j], time=idx[t])
    return out, mu[:, j], sd[:, j]
