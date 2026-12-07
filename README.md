# WeatherMLP — Spatio-Temporal Weather Forecasting (GATv2 + GRU)

Multi-task spatio-temporal weather forecasting across **16 Russian million-plus cities** using a **Graph Attention Network (`GATv2Conv`) + `GRU`** architecture. Given a 7-day meteorological window across all cities, the model jointly predicts next-day **temperature deltas** (`T_max`, `T_min`) and **precipitation intensity class**.

## Key Ideas

- **Spatial graph across 16 cities (`weather/graph.json`):** Each city is connected to its `k = 4` nearest neighbors (`64` directed edges total, strongly connected). Edge attributes encode normalized Haversine distance (`dist_norm`) and unit direction vectors (`dir_x_west_to_east`, `dir_y_south_to_north`) to capture air mass transport.
- **Spatio-temporal architecture (`GATv2 -> GRU`):**
  1. Two `GATv2Conv` layers with `GELU` activations aggregate neighbor weather states for each day in the 7-day window.
  2. A `GRU` processes each city's 7-day sequence of spatial embeddings.
  3. Two task-specific linear heads predict:
     - **Temperature deltas** (`temp_max_tomorrow - temp_max_today`, `temp_min_tomorrow - temp_min_today`) trained with `MSELoss`.
     - **Precipitation class** (`< 0.1 mm`, `0.1–2.5 mm`, `2.5–10 mm`, `>= 10 mm`) trained with `CrossEntropyLoss`.
- **Leak-free time split & normalization:** Chronological `70% / 15% / 15%` (`train / val / test`) split on 20 years of daily data (`2006-11-21` to `2026-11-21`, Open-Meteo ERA5 archive). Feature standardization (`mean`, `std`) is computed strictly on the training split.
- **Cyclical feature encoding:** Day-of-year and dominant wind direction are encoded as `sin`/`cos` pairs.

## Dataset

Located in `weather/`:
- `16` CSV files (`7,306` daily rows each, `timezone=auto`, zero missing values) for: `chelyabinsk`, `kazan`, `krasnodar`, `krasnoyarsk`, `moscow`, `nizhny_novgorod`, `novosibirsk`, `omsk`, `perm`, `rostov_on_don`, `saint_petersburg`, `samara`, `ufa`, `volgograd`, `voronezh`, `yekaterinburg`.
- `graph.json`: Fixed city ordering, coordinates, `edge_index` `(2, 64)`, and `edge_attr` `(64, 3)`.

## Early Validation Results

Preliminary 45-epoch CPU run (`hidden=32`, `AdamW`, `lr=1e-3`, `batch_size=32`):

| Model | Val Temp MAE (°C) | Val Precip Accuracy |
| --- | :---: | :---: |
| Persistence / Majority Baseline | `2.431 °C` | `46.7%` |
| **GATv2 + GRU (Epoch 25 best)** | **`1.969 °C`** | **`56.4%`** |

## Project Structure

- [prepare_data.py](prepare_data.py) — Loads the 16 city CSVs, engineers cyclical and delta features, performs chronological splitting and train-only normalization, and builds `CitiesDataset` / `DataLoader`s.
- [train.py](train.py) — Defines `GAT_Weather` (`GATv2Conv` + `GRU` + dual heads) and runs training/validation with baseline comparison.
- [train_colab.ipynb](train_colab.ipynb) — Self-contained Google Colab notebook with GPU support and best-checkpoint saving (`best_model.pth`).
- [check_corr.py](check_corr.py) — Exploratory correlation heatmap script for daily features and next-day temperature delta.
- [weather/](weather/) — 20-year city datasets and static `graph.json`.

## Quick Start

```bash
pip install torch torch-geometric pandas numpy matplotlib seaborn
python train.py
```

Or open [train_colab.ipynb](train_colab.ipynb) in Google Colab with a GPU runtime.

## Roadmap

- **Architecture exploration & ablation studies:** Compare `GATv2 + GRU` against a graph-free `GRU` baseline, experiment with alternative spatio-temporal architectures, regularization, and LR scheduling, and evaluate per-class precipitation metrics (macro F1, confusion matrix).
- **Backend & live inference:** Build a backend API service to fetch recent 7-day weather windows from Open-Meteo and serve next-day forecasts across all 16 cities.
