# WeatherMLP — Spatio-Temporal Weather Forecasting (GATv2 + GRU)

Spatio-temporal weather forecasting across **16 Russian million-plus cities** using **Graph Attention Networks (`GATv2Conv`) + `GRU`**. Given a 7-day meteorological window across all cities, two specialized models predict next-day **temperature deltas** (`T_max`, `T_min`) and **3-class precipitation intensity** (`dry`, `precip`, `heavy`).

## Architecture

- **Spatial graph (`weather/graph.json`):** 16 cities connected to `k = 4` nearest neighbors (`64` directed edges, strongly connected). Edge attributes store normalized Haversine distance (`dist_norm`) and unit direction vectors (`dir_x_west_to_east`, `dir_y_south_to_north`).
- **Residual `GATv2 -> GRU` (`train_gat_gru.py`, `train_colab.ipynb`):**
  1. Per-day city encoder: `Linear(14 -> 32) -> LayerNorm -> SiLU`.
  2. Residual multi-head graph attention: `GATv2Conv(32 -> 32, heads=4, concat=False, dropout=0.1)` with skip-connection `GELU(LayerNorm(local + graph))`.
  3. Temporal modeling: `GRU(32 -> 64)` over the 7-day window + `Dropout(0.2)`.
  4. Two specialized models (outperformed single multi-task model on both tasks):
     - **Temperature model (`out=2`):** predicts `delta_temp_max`, `delta_temp_min` trained with `HuberLoss`.
     - **Precipitation model (`out=3`):** predicts 3 intensity classes (`< 0.1 mm`, `0.1–5 mm`, `>= 5 mm`) trained with `sqrt`-class-weighted `CrossEntropyLoss` and `log1p` input precipitation scaling.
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
| `GATv2 + GRU` + skip + `heads=4` + `Dropout` (multi-task, 4 classes) | `6.027` | `1.673 °C` | `57.0%` |
| **Separate `GATv2 + GRU` (`Huber` temp / `sqrt`-CE 3-class precip)** | `1.228 / 0.851` | **`1.655 °C`** | **`63.9%`** |

**Held-out Test Split (best separate checkpoints):**
- **Temperature (`HuberLoss`):** **MAE `1.684 °C`** (`T_max`: `1.810 °C`, `T_min`: `1.559 °C`)
- **Precipitation (3 classes, `sqrt`-weighted `CrossEntropyLoss` + `log1p` input):** **Accuracy `61.9%`** (`+15.2%` over majority baseline) | **Macro F1: `0.548`**

| Precipitation Class | Precision | Recall | F1 | Support |
| --- | :---: | :---: | :---: | :---: |
| `0`: dry (`< 0.1 mm`) | `0.711` | `0.751` | `0.731` | `8,002` |
| `1`: precip (`0.1–5 mm`) | `0.612` | `0.540` | `0.574` | `7,553` |
| `2`: heavy (`>= 5 mm`) | `0.307` | `0.376` | `0.338` | `1,885` |

> Key findings:
> 1. **Skip-connections unlocked the spatial graph:** A naive `GATv2` without skip-connections *underperformed* the graph-free `GRU` baseline (`1.969 °C` vs `1.882 °C`) because neighbor aggregation blurred local city signals. Adding residual skip-connections + `LayerNorm` cut MAE by **`-0.23 °C`** over `GRU`-only and **`-0.78 °C`** over persistence.
> 2. **Decoupling tasks + class weighting fixed precipitation:** In multi-task training, precipitation peaked around epoch 13 while temperature kept improving until epoch 40. Splitting into two specialized models with `sqrt` class weights, `log1p` precipitation input, and 3 clean classes lifted **Macro F1** from `0.331` (unweighted 4-class) → `0.434` (weighted 4-class) → **`0.548`** (3-class, with `85.8%` of heavy rain days flagged as wet).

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

- **Backend & live inference:** Build a FastAPI service that fetches recent 7-day weather windows across all 16 cities from Open-Meteo, applies saved normalization stats (`scaler.npz`), and serves next-day temperature and precipitation forecasts.
