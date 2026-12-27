# HyWind-Net: controlled one-hour wind speed forecasting at two North African stations

Code for the manuscript IJSEKE-D-26-00153 (second revision).

## Data
Download `data adrar.csv` and `data tataouine.csv` from 4TU.ResearchData, https://doi.org/10.4121/c5da8706-296f-48b6-8629-38adb7cec57c.v1 (CC BY-NC 4.0). The files are not redistributed here.

MD5: `cb2f05945f6bc47da730007b9e734c1c` (Adrar), `cab593c35d5914d3c385b3de697b005c` (Tataouine).

## Run
```
pip install -r requirements.txt
export HYWIND_DATA=/path/to/csv_folder HYWIND_OUT=results
python run_all.py
```

| File | Purpose |
|---|---|
| config.py | all settings (periods, window, layer sizes, seeds) |
| data_prep.py | loading, gap handling inside splits, training-year scaling, windows |
| models.py | HyWind-Net and the reduced variants |
| train.py | training with early stopping on 2018; test predictions in m/s |
| baselines.py | persistence, ARIMA, SVR |
| analysis.py | metrics, Diebold-Mariano tests, cross-lag correlation |
| benchmark.py | training and inference time |
| results_summary.json, runtime.json, test_predictions_seed0.csv | outputs of the reported run |
| run_all.py | runs everything in order |
| diagrams.py, figures.py | manuscript figures |

## Protocol
Common period 2015-2019; training 2015-2017, validation 2018, test 2019. Target: WS50M one hour ahead at both stations. Seeds 0, 1, 2.
