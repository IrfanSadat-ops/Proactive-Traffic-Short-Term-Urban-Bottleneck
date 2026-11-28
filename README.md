# Proactive-Traffic

Short-term urban bottleneck prediction via LSTM and speed thresholding.

**Irfan Sadat (232007112) · Iktear Haque Efty (232006912)**
Instructor: Antu Chowdhury — CSE436 Sec 3

## What it does

1. **Greenshields calibration** — speed is derived from volume, because the
   dataset has no speed sensor data:
   `Speed(j,t) = 60 × (1 − Volume(j,t) / Capacity_j)`,
   where `Capacity_j = max volume at junction j`, clipped to 0–60 km/h.
2. **Sliding window** — past 24 steps (2 hours at 5-min resolution) of
   `[Volume, Speed]` predict speed 6 steps (30 min) and 12 steps (60 min) ahead.
3. **Stacked LSTM** — LSTM(64) + Dropout(0.2) → LSTM(32) → Dense(1).
4. **Persistence-filtered bottleneck engine** — alert only if predicted speed
   ≤ 15 km/h (HCM LOS F) for ≥ 3 consecutive steps (≥ 15 min). This removes
   false alarms from brief traffic-light stops.
5. **Baselines & metrics** — ARIMA, Linear Regression, MLP. Regression:
   MAE / RMSE / R². Classification: Precision / Recall / F1 / FAR
   (`FAR = FP / (FP + TN)`). Split is chronological: 70% train / 15% val / 15% test,
   scaler fit on train only.

## Results — PEMS05 (January 2024)

Dataset: California PeMS District 5, sensor 501011151, January 2024 —
8,928 rows, 5-min steps, flow only (speed via Greenshields, Vf = 60 km/h,
capacity 535). Full run, 50 epochs. LSTM beats every baseline at both
horizons, and both horizons beat the proposal target of R² > 0.85.
(Exact numbers vary slightly between runs — LSTM random init.)

### 30-min horizon

| Model | MAE | RMSE | R² | Precision | Recall | F1 | FAR |
|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM | 2.148 | 2.931 | 0.968 | 0.897 | 0.549 | 0.681 | 0.008 |
| Naive | 3.295 | 4.537 | 0.924 | 0.641 | 0.641 | 0.641 | 0.043 |
| Linear | 2.506 | 3.534 | 0.954 | 0.729 | 0.493 | 0.588 | 0.022 |
| MLP | 2.344 | 3.151 | 0.963 | 0.830 | 0.514 | 0.635 | 0.013 |
| ARIMA | 3.253 | 4.480 | 0.925 | 0.628 | 0.655 | 0.641 | 0.046 |

### 60-min horizon

| Model | MAE | RMSE | R² | Precision | Recall | F1 | FAR |
|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM | 2.290 | 3.082 | 0.965 | 0.941 | 0.451 | 0.610 | 0.003 |
| Naive | 5.043 | 6.665 | 0.835 | 0.444 | 0.444 | 0.444 | 0.066 |
| Linear | 3.247 | 4.481 | 0.925 | 0.561 | 0.261 | 0.356 | 0.024 |
| MLP | 2.612 | 3.553 | 0.953 | 0.917 | 0.387 | 0.545 | 0.004 |
| ARIMA | 5.115 | 6.746 | 0.830 | 0.439 | 0.458 | 0.448 | 0.069 |

Alerts (LSTM, persistence-filtered): **5 at 30 min, 4 at 60 min — 9 total**
on the test set. Full outputs in `results_pems05/` (`metrics.csv`,
`predictions.csv`, `bottleneck_alerts.csv`).

![Actual vs LSTM-predicted speed](results_pems05/actual_vs_predicted.png)
![Speed timeline with LOS F region](results_pems05/speed_timeline.png)
![False Alarm Rate: instantaneous vs persistence-filtered](results_pems05/far_comparison.png)

## Run it

```bash
pip install -r requirements.txt

# Your real dataset:
python proactive_traffic.py --data data/traffic.csv --epochs 30

# Demo — no dataset needed, generates realistic synthetic data:
python proactive_traffic.py --synthetic --epochs 30

# Quick test:
python proactive_traffic.py --synthetic --fast
```

## Dataset format

CSV with three columns (names are auto-detected, case-insensitive):

| DateTime | Junction | Vehicles |
|---|---|---|
| 2015-11-01 00:00:00 | 1 | 12 |
| 2015-11-01 00:05:00 | 1 | 15 |

Accepted aliases: time = `DateTime / datetime / timestamp`,
junction = `Junction / junction_id`, volume = `Vehicles / volume / count`.
Put your file at `data/traffic.csv` (or pass `--data <path>`).

The proposal assumes 5-minute data. The script detects the time step from
your file; if it is hourly, horizons are reported in steps × that step,
so check the printed "Detected time step" line.

## Outputs (`results/`)

| File | What it is |
|---|---|
| `metrics.csv` | MAE / RMSE / R² / Precision / Recall / F1 / FAR for every model × horizon |
| `predictions.csv` | Test-set actual vs LSTM-predicted speed, with bottleneck flags |
| `bottleneck_alerts.csv` | One row per persistence-filtered alert (junction, start, end, duration) |
| `actual_vs_predicted.png` | Actual vs predicted speed, 30-min horizon |
| `speed_timeline.png` | Speed timeline with the LOS F (≤ 15 km/h) region shaded |
| `far_comparison.png` | False Alarm Rate: instantaneous vs persistence-filtered thresholding |

## Colab — paste kore chalano

- `Proactive_Traffic_Colab.ipynb` — Colab e khule cell gulo krom moto Run koro: install → dataset upload → code → results.
- `proactive_traffic_paste.py` — Colab er ekta cell e pura file ta paste kore Run koro. Kono command-line argument lage na; upore `DATA_FILE = "traffic.csv"` ar `EPOCHS = 30` bodle nilei hobe. `traffic.csv` na thakle synthetic demo data diye cholbe.

## Files

- `proactive_traffic.py` — the whole implementation (single file, ~800 lines)
- `proactive_traffic_paste.py` — same code, paste-friendly (no argparse)
- `Proactive_Traffic_Colab.ipynb` — ready Colab notebook
- `requirements.txt` — dependencies
- `data/` — put `traffic.csv` here

## Notes for the report

- If TensorFlow / sklearn / statsmodels is missing, the script prints a
  warning and skips just that model instead of crashing — install them
  from `requirements.txt` for the full comparison.
- The expected findings in the proposal (LSTM beats ARIMA/Linear/MLP,
  persistence filter cuts FAR by >30%, R² > 0.85 at 30 min) can be checked
  directly in `results/metrics.csv` and `results/far_comparison.png`.
  On synthetic demo data the numbers will differ from real data — report
  the numbers from your real dataset.
