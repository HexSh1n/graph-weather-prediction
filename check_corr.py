import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

df = pd.read_csv('./weather/ufa.csv')
df['next_temp_mean'] = df['temperature_2m_mean'].shift(-1)
df['temp_delta'] = df['next_temp_mean'] - df['temperature_2m_mean'] #tommorow - today
df['yesterday_humidity_min'] = df['relative_humidity_2m_min'].shift(1)
df['humidity_delta'] = df['relative_humidity_2m_min'] - df['yesterday_humidity_min'] #today - yesterday

cols_for_corr = ['temperature_2m_max','temperature_2m_min','temperature_2m_mean', 'temp_delta', 'precipitation_sum','precipitation_hours','windspeed_10m_max','windgusts_10m_max','winddirection_10m_dominant','shortwave_radiation_sum','et0_fao_evapotranspiration','relative_humidity_2m_max', 'humidity_delta','relative_humidity_2m_min','pressure_msl_max','pressure_msl_min']
corr_matrix = df[cols_for_corr].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5, vmin=-1, vmax=1, center=0)
plt.title('Взаимосвязь погодных параметров')
plt.xticks(rotation=30, ha='right') 
plt.tight_layout() 
plt.show()
