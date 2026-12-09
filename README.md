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

**Held-out Test Split (best checkpoint):**
- **Test Loss:** `6.283` | **Test Temp MAE:** `1.679 °C` | **Test Precip Acc:** `56.4%`

> Key finding: A naive `GATv2` without skip-connections *underperformed* the graph-free `GRU` baseline (`1.969 °C` vs `1.882 °C`) because neighbor aggregation blurred local city signals. Adding a residual skip-connection + `LayerNorm` let the graph learn neighbor corrections on top of local features, cutting MAE by **`-0.21 °C`** over `GRU`-only and **`-0.76 °C`** over persistence.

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
python train_gat_gru.py
python test.py
```

Or open [train_colab.ipynb](train_colab.ipynb) in Google Colab with a GPU runtime.

## Roadmap

- **Architecture exploration & ablation studies:** Compare `GATv2 + GRU` against a graph-free `GRU` baseline, experiment with alternative spatio-temporal architectures, regularization, and LR scheduling, and evaluate per-class precipitation metrics (macro F1, confusion matrix).
- **Backend & live inference:** Build a backend API service to fetch recent 7-day weather windows from Open-Meteo and serve next-day forecasts across all 16 cities.
