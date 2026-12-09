# WeatherMLP — Spatio-Temporal Weather Forecasting (GATv2 + GRU)

Multi-task spatio-temporal weather forecasting across **16 Russian million-plus cities** using a **Graph Attention Network (`GATv2Conv`) + `GRU`** architecture. Given a 7-day meteorological window across all cities, the model jointly predicts next-day **temperature deltas** (`T_max`, `T_min`) and **precipitation intensity class**.

## Architecture

- **Spatial graph (`weather/graph.json`):** 16 cities connected to `k = 4` nearest neighbors (`64` directed edges, strongly connected). Edge attributes store normalized Haversine distance (`dist_norm`) and unit direction vectors (`dir_x_west_to_east`, `dir_y_south_to_north`).
- **Residual `GATv2 -> GRU` (`train_gat_gru.py`):**
  1. Per-day city encoder: `Linear(14 -> 32) -> LayerNorm -> SiLU`.
  2. Residual multi-head graph attention: `GATv2Conv(32 -> 32, heads=4, concat=False, dropout=0.1)` with skip-connection `GELU(LayerNorm(local + graph))`.
  3. Temporal modeling: `GRU(32 -> 64)` over the 7-day window + `Dropout(0.2)`.
  4. Multi-task heads:
     - Temperature deltas (`delta_temp_max`, `delta_temp_min`) trained with `MSELoss`.
     - Precipitation intensity class (`< 0.1 mm`, `0.1–2.5 mm`, `2.5–10 mm`, `>= 10 mm`) trained with `CrossEntropyLoss`.
- **Graph-free `GRU` baseline (`train_gru_only.py`):**
  Processes each city independently without neighbor message passing (`Linear(14 -> 32) -> LayerNorm -> SiLU -> GRU(32 -> 64) -> Linear(64 -> 32) -> GELU -> Dropout(0.3)` + identical dual heads) to isolate the exact contribution of the spatial graph.
- **Leak-free time split & normalization:** Chronological `70% / 15% / 15%` (`train / val / test`) split on 20 years of daily data (`2006-11-21` to `2026-11-21`, Open-Meteo ERA5 archive). Feature `mean` and `std` are computed strictly on `train` and saved to `scaler.npz`.

## Dataset

Located in `weather/`:
- `16` CSV files (`7,306` daily rows each, `timezone=auto`, zero missing values) for: `chelyabinsk`, `kazan`, `krasnodar`, `krasnoyarsk`, `moscow`, `nizhny_novgorod`, `novosibirsk`, `omsk`, `perm`, `rostov_on_don`, `saint_petersburg`, `samara`, `ufa`, `volgograd`, `voronezh`, `yekaterinburg`.
- `graph.json`: Fixed city ordering, coordinates, `edge_index` `(2, 64)`, and `edge_attr` `(64, 3)`.

## Ablation & Evaluation Results

All models evaluated on the same chronological validation split (`AdamW`, `lr=1e-3`, `ReduceLROnPlateau` where applicable, 50 epochs):

| Model | Val Loss | Val Temp MAE (°C) | Val Precip Acc |
| --- | :---: | :---: | :---: |
| Persistence / Majority Baseline | — | `2.431 °C` | `46.7%` |
| Naive `GATv2 + GRU` (no skip-connection) | `8.108` | `1.969 °C` | `56.4%` |
| `GRU`-only baseline (no graph) | `7.521` | `1.882 °C` | `56.0%` |
| `GATv2 + GRU` + skip-connection + `LayerNorm` | `6.146` | `1.694 °C` | `57.4%` |
| **`GATv2 + GRU` + skip + `heads=4` + `Dropout`** | **`6.027`** | **`1.673 °C`** | **`57.0%`** |

**Held-out Test Split (`test.py`, best `GATv2 + GRU` checkpoint):**
- **Test Loss:** `6.241` | **Test Temp MAE:** `1.693 °C` (`T_max`: `1.815 °C`, `T_min`: `1.571 °C`)
- **Test Precip Accuracy:** `56.4%` | **Macro F1:** `0.331`

| Precipitation Class | Precision | Recall | F1 | Support |
| --- | :---: | :---: | :---: | :---: |
| `0`: dry (`< 0.1 mm`) | `0.621` | `0.871` | `0.725` | `8,002` |
| `1`: light (`0.1–2.5 mm`) | `0.467` | `0.442` | `0.454` | `5,919` |
| `2`: moderate (`2.5–10 mm`) | `0.418` | `0.089` | `0.146` | `2,900` |
| `3`: heavy (`>= 10 mm`) | `0.000` | `0.000` | `0.000` | `619` |

> Key findings:
> 1. A naive `GATv2` without skip-connections *underperformed* the graph-free `GRU` baseline (`1.969 °C` vs `1.882 °C`) because neighbor aggregation blurred local city signals. Adding a residual skip-connection + `LayerNorm` cut MAE by **`-0.21 °C`** over `GRU`-only and **`-0.76 °C`** over persistence.
> 2. Per-class test diagnostics exposed strong class imbalance (`~13:1` dry vs heavy) and unweighted multi-task loss dominance by `MSELoss`, causing zero recall on heavy precipitation (`Macro F1 = 0.331`) despite `56.4%` overall accuracy.

## Project Structure

- [prepare_data.py](prepare_data.py) — Loads the 16 city CSVs, engineers cyclical (`sin`/`cos`) and delta features, performs chronological splitting, saves `scaler.npz`, and builds `CitiesDataset` / `DataLoader`s.
- [train_gat_gru.py](train_gat_gru.py) — Residual multi-head `GATv2 + GRU` model and training loop.
- [train_gru_only.py](train_gru_only.py) — Graph-free `GRU` ablation baseline.
- [test.py](test.py) — Evaluates saved `best_model.pth` on the held-out `test` split.
- [train_colab.ipynb](train_colab.ipynb) — Google Colab GPU training notebook (loads `weather/` from Google Drive).
- [check_corr.py](check_corr.py) — Exploratory correlation heatmap script.
- [weather/](weather/) — 20-year city datasets and static `graph.json`.

## Quick Start

```bash
pip install torch torch-geometric pandas numpy matplotlib seaborn
python train_gat_gru.py      # Residual GATv2 + GRU (main model)
python train_gru_only.py     # Graph-free GRU ablation baseline
python test.py               # Held-out test metrics, confusion matrix & Macro F1
```

Or open [train_colab.ipynb](train_colab.ipynb) in Google Colab with a GPU runtime.

## Roadmap

- **Precipitation class-imbalance tuning:** Add class-weighted `CrossEntropyLoss`, multi-task loss weighting (`loss_temp + alpha * loss_precip`), and `log1p` precipitation scaling to lift Macro F1 on moderate and heavy rain classes without degrading temperature MAE.
- **Backend & live inference:** Build a backend API service to fetch recent 7-day weather windows from Open-Meteo and serve next-day forecasts across all 16 cities.
