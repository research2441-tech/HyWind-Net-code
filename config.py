"""Single source of truth for every experimental setting."""
from pathlib import Path
import os
DATA_DIR = Path(os.environ.get("HYWIND_DATA", "."))
OUT_DIR = Path(os.environ.get("HYWIND_OUT", "results"))
FILES = {"Adrar-Sebaa": "data adrar.csv", "Tataouine": "data tataouine.csv"}
STATIONS = list(FILES)
FEATURES = ["WS50M", "WS10M", "T2M", "PS"]          # order used along the feature axis
TARGET = "WS50M"
WINDOW, HORIZON = 24, 1                              # hours
# Common period of both records, split by calendar year
TRAIN = ("2015-01-01 00:00", "2017-12-31 23:00")
VAL = ("2018-01-01 00:00", "2018-12-31 23:00")
TEST = ("2019-01-01 00:00", "2019-12-31 23:00")
FILTERS, KERNEL_F = 64, 2
HIDDEN, D_K, DENSE = 128, 64, 64
LR, BATCH, MAX_EPOCHS, PATIENCE = 1e-3, 64, 50, 8
SEEDS = [0, 1, 2]
MAPE_FLOOR = 1.0                                     # m/s, calm hours excluded from MAPE
