import json
import pandas as pd
import numpy as np
from numpy import pi
import torch
from torch.utils.data import Dataset, DataLoader

with open('weather/graph.json', encoding='utf-8') as file:
    graph = json.load(file)

bins = [0.1, 2.5, 10]

class CitiesDataset(Dataset):
    def __init__(self, x: torch.Tensor, y_temp: torch.Tensor, y_precip: torch.Tensor, window: int = 7):
        self.x = x
        self.y_temp = y_temp
        self.y_precip = y_precip
        self.window = window
    
    def __len__(self):
        return len(self.x) - self.window + 1

    def __getitem__(self, index):
        x = self.x[index : index + self.window]
        y_temp = self.y_temp[index + self.window - 1]
        y_precip = self.y_precip[index + self.window - 1]
        return x, y_temp, y_precip

def return_dataset(scaler_path: str = "scaler.npz"):
    all_x = []
    all_y_precip = []
    all_y_temp = []
    for city in graph['cities']:
        data = pd.read_csv(f'./weather/{city}.csv').sort_values('date')
        dayOfYear = pd.to_datetime(data['date']).dt.dayofyear
        data['day_sin'] = np.sin(2*pi*dayOfYear/365.25)
        data['day_cos'] = np.cos(2*pi*dayOfYear/365.25)
        data['wind_sin'] = np.sin(np.deg2rad(data['winddirection_10m_dominant']))
        data['wind_cos'] = np.cos(np.deg2rad(data['winddirection_10m_dominant']))
        data['temp_min_tomorrow'] = data['temperature_2m_min'].shift(-1)
        data['temp_max_tomorrow'] = data['temperature_2m_max'].shift(-1)
        data['precipitation_tomorrow'] = data['precipitation_sum'].shift(-1)
        data['temp_min_delta'] = data['temp_min_tomorrow'] - data['temperature_2m_min']
        data['temp_max_delta'] = data['temp_max_tomorrow'] - data['temperature_2m_max']
        data = data[:-1]

        x = data[['day_sin', 'day_cos', 'temperature_2m_max','temperature_2m_min','precipitation_sum','precipitation_hours',
                'windspeed_10m_max','windgusts_10m_max','wind_sin', 'wind_cos', 
                'shortwave_radiation_sum', 'relative_humidity_2m_min','pressure_msl_max','pressure_msl_min']].to_numpy()
        y_temp = data[['temp_max_delta', 'temp_min_delta']].to_numpy()

        all_x.append(x)
        all_y_temp.append(y_temp)
        all_y_precip.append(np.digitize(data['precipitation_tomorrow'], bins))

    x = np.stack(all_x, axis=1)
    y_temp = np.stack(all_y_temp, 1)
    y_precip = np.stack(all_y_precip, 1)

    len_x = len(x)
    train_end = int(len_x*0.7)
    val_end = int(len_x*0.85)
    x_train = x[:train_end] # 70%
    x_val = x[train_end : val_end] # 15%
    x_test = x[val_end:] # 15%

    mean = x_train.mean((0,1), keepdims=True)
    std = x_train.std((0,1), keepdims=True)
    if scaler_path:
        np.savez(scaler_path, mean=mean, std=std)

    x_train_norm = (x_train - mean) / (std + 1e-8)
    x_val_norm = (x_val - mean) / (std + 1e-8)
    x_test_norm = (x_test - mean) / (std + 1e-8)

    y_temp_train = y_temp[:train_end]
    y_temp_val = y_temp[train_end : val_end]
    y_temp_test = y_temp[val_end:]

    y_precip_train = y_precip[:train_end]
    y_precip_val = y_precip[train_end : val_end]
    y_precip_test = y_precip[val_end:]

    x_train_norm = torch.tensor(x_train_norm, dtype=torch.float32)
    x_val_norm = torch.tensor(x_val_norm, dtype=torch.float32)
    x_test_norm = torch.tensor(x_test_norm, dtype=torch.float32)

    y_temp_train = torch.tensor(y_temp_train, dtype=torch.float32)
    y_temp_val = torch.tensor(y_temp_val, dtype=torch.float32)
    y_temp_test = torch.tensor(y_temp_test, dtype=torch.float32)

    y_precip_train = torch.tensor(y_precip_train, dtype=torch.long)
    y_precip_val = torch.tensor(y_precip_val, dtype=torch.long)
    y_precip_test = torch.tensor(y_precip_test, dtype=torch.long)

    train_ds = CitiesDataset(x_train_norm, y_temp_train, y_precip_train, 7)
    eval_ds = CitiesDataset(x_val_norm, y_temp_val, y_precip_val, 7)
    test_ds = CitiesDataset(x_test_norm, y_temp_test, y_precip_test, 7)

    train_dl = DataLoader(train_ds, 32, True)
    val_dl = DataLoader(eval_ds, 32, False)
    test_dl = DataLoader(test_ds, 32, False)

    return train_dl, val_dl, test_dl