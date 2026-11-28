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
on the test set. Full outputs are in this repo: `metrics.csv`, `predictions.csv`, `bottleneck_alerts.csv`.

![Actual vs LSTM-predicted speed](actual_vs_predicted.png)
![Speed timeline with LOS F region](speed_timeline.png)
![False Alarm Rate: instantaneous vs persistence-filtered](far_comparison.png)

## Run it (Google Colab)

Upload `pems05_2024_sensor501011151.csv` to Colab, run `!pip install -q statsmodels`, then paste `proactive_traffic_final_v2_paste_pems05.py` into one cell and Run (`EPOCHS = 50` by default). Or open `final.ipynb` and run the cells.

## Dataset

`pems05_2024_sensor501011151.csv` — California PeMS District 5, sensor 501011151, January 2024. 8,928 rows, 5-min steps. Columns:

| datetime | junction | volume |
|---|---|---|
| 2024-01-01 00:00:00 | PEMS05-501011151 | 51 |
| 2024-01-01 00:05:00 | PEMS05-501011151 | 59 |

Flow only — speed is derived with Greenshields (Vf = 60 km/h, capacity = max volume = 535). Source: EvoXXLTraffic (PEMS05, January 2024), Hugging Face, CC BY-NC 4.0. Original data: California PeMS (pems.dot.ca.gov).

## Outputs

| File | What it is |
|---|---|
| `metrics.csv` | MAE / RMSE / R² / Precision / Recall / F1 / FAR for every model × horizon |
| `predictions.csv` | Test-set actual vs LSTM-predicted speed, with bottleneck flags |
| `bottleneck_alerts.csv` | One row per persistence-filtered alert (start, end, duration) |
| `actual_vs_predicted.png` | Actual vs predicted speed, 30-min horizon |
| `speed_timeline.png` | Speed timeline with the LOS F (≤ 15 km/h) region shaded |
| `far_comparison.png` | False Alarm Rate: instantaneous vs persistence-filtered thresholding |

## Files

- `proactive_traffic_final_v2_paste_pems05.py` — the whole implementation, paste-friendly (no command-line arguments)
- `final.ipynb` — the same code as a Colab notebook, with run outputs
- `pems05_2024_sensor501011151.csv` / `.xlsx` — the dataset (January 2024, sensor 501011151)
- `metrics.csv`, `predictions.csv`, `bottleneck_alerts.csv` — results of the full 50-epoch run
- `actual_vs_predicted.png`, `speed_timeline.png`, `far_comparison.png` — result plots

## Notes for the report

- If TensorFlow / sklearn / statsmodels is missing, the script prints a warning and skips just that model instead of crashing.
- The expected findings in the proposal (LSTM beats ARIMA/Linear/MLP, persistence filter cuts FAR, R² > 0.85 at 30 min) can be checked directly in `metrics.csv` and `far_comparison.png`.
- On synthetic demo data the numbers will differ from real data — report the numbers from the real dataset.
- Naive is an additional baseline, not one of the proposal baselines (ARIMA, Linear Regression, MLP).
