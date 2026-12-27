"""Train one variant with one seed: python train.py --model HyWind-Net --seed 0 [--station Tataouine]"""
import argparse, json, time, copy, numpy as np, torch
import config as C
from data_prep import make_sets
from models import Net, VARIANTS

def run(model, seed, station=None, threads=1, save_attention=False):
    tag = f"{model}{'@' + station if station else ''}_s{seed}"
    if (C.OUT_DIR / f"{tag}.json").exists(): return
    torch.set_num_threads(threads); torch.manual_seed(seed); np.random.seed(seed)
    S, mu, sd = make_sets([station] if station else None)
    T = {k: (torch.tensor(v["x"]), torch.tensor(v["y"])) for k, v in S.items()}
    L = T["train"][0].shape[2]
    net = Net(L, **VARIANTS[model]); opt = torch.optim.Adam(net.parameters(), lr=C.LR); mse = torch.nn.MSELoss()
    def predict(k):
        net.eval()
        with torch.no_grad(): return torch.cat([net(b) for b in T[k][0].split(1024)])
    x, y = T["train"]; hist, best, wait, t0 = [], (np.inf, None, 0), 0, time.time()
    for ep in range(1, C.MAX_EPOCHS + 1):
        net.train(); tot = 0.
        for i in torch.randperm(len(x)).split(C.BATCH):
            opt.zero_grad(); l = mse(net(x[i]), y[i]); l.backward(); opt.step(); tot += l.item() * len(i)
        v = mse(predict("val"), T["val"][1]).item(); hist.append((tot / len(x), v))
        if v < best[0]: best, wait = (v, copy.deepcopy(net.state_dict()), ep), 0
        else:
            wait += 1
            if wait >= C.PATIENCE: break
    train_s = time.time() - t0; net.load_state_dict(best[1])
    p = predict("test").numpy() * sd + mu                      # back to m/s before any metric
    t1 = time.time(); reps = 300
    with torch.no_grad():
        for i in range(reps): net(T["test"][0][i:i + 1])
    lat = (time.time() - t1) / reps * 1000
    C.OUT_DIR.mkdir(exist_ok=True, parents=True); np.save(C.OUT_DIR / "pred" / f"{tag}.npy", p)
    if save_attention:
        with torch.no_grad(): w = torch.cat([net(b, True)[1] for b in T["test"][0].split(1024)]).numpy()
        np.save(C.OUT_DIR / f"attention_{tag}.npy", w.mean(1))  # mean over query positions
    json.dump(dict(model=model, station=station, seed=seed, history=hist, best_epoch=best[2], epochs=len(hist),
                   val_mse=best[0], train_seconds=train_s, latency_ms=lat,
                   params=sum(q.numel() for q in net.parameters())), open(C.OUT_DIR / f"{tag}.json", "w"))
    e = p - S["test"]["y_raw"]; print(tag, "best epoch", best[2], "of", len(hist), "MAE", np.abs(e).mean(0), "RMSE", (e**2).mean(0)**.5, f"{train_s:.0f}s", flush=True)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--model", default="HyWind-Net"); a.add_argument("--seed", type=int, default=0)
    a.add_argument("--station"); a.add_argument("--threads", type=int, default=1); a = a.parse_args()
    run(a.model, a.seed, a.station, a.threads, a.model == "HyWind-Net" and a.station is None)
