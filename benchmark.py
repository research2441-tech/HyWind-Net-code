"""Runtime measured one model at a time on an otherwise idle machine (2 CPU threads)."""
import json, glob, time, numpy as np, torch
import config as C
from models import Net, VARIANTS
torch.set_num_threads(2); out = {}; n_train = 26280
def bench(cfg, L):
    net = Net(L, **cfg); opt = torch.optim.Adam(net.parameters(), lr=C.LR); x, y = torch.randn(C.BATCH, C.WINDOW, L, 4), torch.randn(C.BATCH, L); t = []
    for i in range(110):
        a = time.perf_counter(); opt.zero_grad(); torch.nn.functional.mse_loss(net(x), y).backward(); opt.step(); t.append(time.perf_counter() - a)
    net.eval(); u = []
    with torch.no_grad():
        for i in range(600): a = time.perf_counter(); net(x[:1]); u.append(time.perf_counter() - a)
    return np.median(t[10:]) * np.ceil(n_train / C.BATCH), np.median(u[100:]) * 1000
for m, c in VARIANTS.items():
    ep = np.mean([json.load(open(f))["epochs"] for f in glob.glob(str(C.OUT_DIR / f"{m}_s*.json"))]); s, l = bench(c, 2); out[m] = dict(sec_per_epoch=s, epochs=ep, train_min=s * ep / 60, latency_ms=l); print(m, out[m])
json.dump(out, open(C.OUT_DIR / "runtime.json", "w"), indent=1, default=float)
