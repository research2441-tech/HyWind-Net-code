"""Schematic figures 1, 2, 4 and 5."""
import sys, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from pathlib import Path
import config as C
O = C.OUT_DIR / "figures"; O.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 8.8, "mathtext.fontset": "stix"})
B, G, Y, R, W = "#d6e4f2", "#dcead2", "#fbeccb", "#f5d9ce", "#f3f3f3"
def box(a, x, y, w, h, t, c, fs=8.6, b=False):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.06", fc=c, ec="#333", lw=.9))
    a.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, weight="bold" if b else "normal", linespacing=1.25)
def arr(a, p, q): a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#333", shrinkA=0, shrinkB=0))
def new(w, h, X, Y_):
    f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y_); a.axis("off"); return f, a
def save(f, n): f.savefig(O / n, dpi=300, bbox_inches="tight", pad_inches=.04); plt.close(f)

# Figure 1: framework
f, a = new(6.9, 2.75, 13.8, 5.5)
box(a, .1, 3.5, 2.7, 1.5, "Hourly records\nAdrar-Sebaa\nTataouine", B)
box(a, 3.5, 3.5, 3.0, 1.5, "Pre-processing\ngap check, alignment,\n2015–2017 scaling", W)
box(a, 7.2, 3.5, 2.8, 1.5, "24 h windows\n24 × 2 × 4 tensor", W)
box(a, 10.8, 3.5, 2.9, 1.5, "Conv2D encoder\n64 filters, 2 × 2", Y)
box(a, 10.8, .6, 2.9, 1.5, "BiLSTM\n128 units per direction", G)
box(a, 7.2, .6, 2.8, 1.5, "Self-attention\n$d_k$ = 64", R)
box(a, 3.5, .6, 3.0, 1.5, "Fully connected\nregression head", B)
box(a, .1, .6, 2.7, 1.5, "WS50M at t + 1\nfor both stations", B, b=True)
for p, q in [((2.8, 4.25), (3.5, 4.25)), ((6.5, 4.25), (7.2, 4.25)), ((10, 4.25), (10.8, 4.25)), ((12.25, 3.5), (12.25, 2.1)), ((10.8, 1.35), (10, 1.35)), ((7.2, 1.35), (6.5, 1.35)), ((3.5, 1.35), (2.8, 1.35))]: arr(a, p, q)
save(f, "fig01.png")

# Figure 2: convolution over one hourly slice
f, a = new(6.9, 2.7, 13.8, 5.4)
v = ["WS50M", "WS10M", "T2M", "PS"]
for i, s in enumerate(["Adrar-Sebaa", "Tataouine"]):
    a.text(1.75, 3.35 - i * .9, s, ha="right", va="center")
    for j in range(4): a.add_patch(Rectangle((1.9 + j * .95, 2.9 - i * .9), .95, .9, fc=Y if j < 2 else W, ec="#333", lw=.8))
for j, n in enumerate(v): a.text(2.375 + j * .95, 4.0, n, ha="center", fontsize=7.4)
a.add_patch(Rectangle((1.9, 2.0), 1.9, 1.8, fill=False, ec="#b5452a", lw=2.2))
a.text(3.8, 1.55, "one hourly slice, 2 × 4", ha="center"); a.text(3.6, .95, "2 × 2 kernel, no padding, three positions", ha="center", color="#b5452a")
arr(a, (5.85, 2.9), (6.75, 2.9))
for k in range(4): a.add_patch(Rectangle((7.0 + k * .16, 2.35 + k * .16), 1.8, .6, fc=G, ec="#333", lw=.8))
for j in (1, 2): a.plot([7.48 + j * .6] * 2, [2.83, 3.43], color="#333", lw=.6)
a.text(8.1, 1.55, "64 feature maps, 1 × 3", ha="center"); a.text(8.4, .95, "ReLU, no pooling", ha="center")
arr(a, (9.5, 2.9), (10.4, 2.9)); box(a, 10.5, 2.2, 1.35, 1.4, "Flatten\n192", W); arr(a, (11.85, 2.9), (12.4, 2.9))
a.text(12.5, 2.9, "to BiLSTM\n(hour $t$)", va="center"); save(f, "fig02.png")

# Figure 4: architecture with tensor shapes
f, a = new(6.9, 2.3, 13.8, 4.6)
L = [("Input window", "24 × 2 × 4", B), ("Conv2D per hour\n64 @ 2 × 2, ReLU", "24 × 192", Y), ("BiLSTM\n2 × 128", "24 × 256", G), ("Self-attention\nQ, K, V: 64", "24 × 64", R), ("Flatten", "1536", W), ("Dense 64\nReLU", "64", B), ("Dense 2\nlinear", "2 wind speeds", B)]
wd = [1.65, 2.35, 1.6, 2.0, 1.15, 1.35, 1.5]; x = .05
for i, ((t, s, c), w) in enumerate(zip(L, wd)):
    box(a, x, 1.6, w, 1.7, t, c, 7.6); a.text(x + w / 2, 1.1, s, ha="center", va="center", fontsize=8)
    if i < 6: arr(a, (x + w, 2.45), (x + w + .35, 2.45))
    x += w + .35
a.text(6.9, .45, "Output shape of each stage is given below its block (batch dimension omitted)", ha="center", fontsize=9, style="italic"); save(f, "fig04.png")

# Figure 5: flowchart
f, a = new(5.6, 6.1, 11.2, 12.2)
S = [("Load both hourly records", W), ("Common period 2015–2019, gap check per split", W), ("Chronological split: 2015–2017 / 2018 / 2019", W), ("Fit scaling constants on 2015–2017 only", W), ("Build 24 h windows inside each split", W), ("Train HyWind-Net with Adam on 2015–2017", Y)]
y = 11.2
for i, (t, c) in enumerate(S):
    box(a, 1.0, y, 7.6, .8, t, c); y -= 1.35
    if i < 5: arr(a, (4.8, y + 1.35), (4.8, y + .8))
yt = y + 1.35
box(a, 1.0, y - .05, 7.6, .85, "2018 loss improved within 8 epochs and epoch < 50?", R); arr(a, (4.8, yt), (4.8, y + .8))
a.plot([8.6, 9.6, 9.6], [y + .37, y + .37, yt + .4], color="#333", lw=1.1); arr(a, (9.6, yt + .4), (8.6, yt + .4)); a.text(9.75, y + 1.0, "yes", va="center")
a.text(5.0, y - .3, "no", va="center"); y0 = y - .05; y -= 1.35
for t, c in [("Restore weights of the best 2018 epoch", G), ("Predict 2019 once and convert to m/s", G), ("Regression metrics, DM test, ablation, runtime", B)]:
    box(a, 1.0, y, 7.6, .8, t, c); arr(a, (4.8, y0), (4.8, y + .8)); y0 = y; y -= 1.35
a.set_ylim(y + 1.2, 12.1); save(f, "fig05.png")
