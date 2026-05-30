import pandas as pd 
import numpy as np
from pathlib import Path

#1- Definir rutas de los archivos de datos
DATA_RAW = Path("./data/f1_strategy_dataset_v4.csv")
DATA_PROCESSED = Path("./data/f1_strategy_dataset_v4_processed.csv")

#2- Crear directorio para los archivos de datos procesados
DATA_PROCESSED.parent.mkdir(parents=True, exist_ok=True)

#3- Cargar el dataset original
try:
    df = pd.read_csv(DATA_RAW)
except FileNotFoundError:
    print(f" Error: No se encuentra el dataset {DATA_RAW}")
    exit()

print("Dataset original cargado con éxito. Número de filas:", len(df))
print(f"forma del dataset original: {df.shape}")

# 4- Muestra la información general del dataset
print("=" * 60)
print("Información general del dataset")
print("=" * 60)
df.info()

print("\n" + "=" * 60)
print("Resumen estadístico de las columnas")
print("=" * 60)
print(df.describe())

print("\n" + "=" * 60)
print("Valores nulos por columna")
print("=" * 60)
nulos = df.isnull().sum()
print(nulos[nulos > 0]) 

if nulos.sum() == 0:
    print("No hay valores nulos en el dataset")

#5- Normalizar el dataset. 
# A- Duplicados
duplicados = df.duplicated().sum()
print(f"\nNúmero de filas duplicadas: {duplicados}")
if duplicados == 0:
    print("No hay filas duplicadas en el dataset")

# B- Corregir la columna 'LapTime (s)'
print("\nPrimeros valores de LapTime:")
print(df['LapTime (s)'].head(15))

print(f"\nValor mínimo: {df['LapTime (s)'].min()}")
print(f"Valor máximo: {df['LapTime (s)'].max()}")

# Convierte los valores de LapTime a segundos si parecen estar en milisegundos
df['LapTime (s)'] = df['LapTime (s)'].apply(
    lambda x: x / 1000 if x > 200 else x
)
print(f"\n\ LapTime convertido correctamente a segundos")
print(f"Nuevo rango: {df['LapTime (s)'].min()} - {df['LapTime (s)'].max()}")

# C- Corregir los valores Nulos de Position y Stint,Position_Change y Cumulative_Degradation
print("\nNulos antes de imputación:")
print(f"Position: {df['Position'].isnull().sum()}")
print(f"Stint: {df['Stint'].isnull().sum()}")
print(f"Position_Change: {df['Position_Change'].isnull().sum()}")
print(f"Cumulative_Degradation: {df['Cumulative_Degradation'].isnull().sum()}")

df['Position'] = df['Position'].ffill().bfill()
df['Stint'] = df['Stint'].ffill().bfill()
df['Position_Change'] = df['Position_Change'].ffill().bfill()
df['Compound'] = df['Compound'].ffill().bfill()
df['Cumulative_Degradation'] = df['Cumulative_Degradation'].ffill().bfill()

print("\nValores nulos imputados y convertidos a enteros")
print(f"Nulos restantes en Position: {df['Position'].isnull().sum()}")
print(f"Nulos restantes en Compound: {df['Compound'].isnull().sum()}")
print(f"Nulos restantes en Stint: {df['Stint'].isnull().sum()}")
print(f"Nulos restantes en Position_Change: {df['Position_Change'].isnull().sum()}")
print(f"Nulos restantes en Cumulative_Degradation: {df['Cumulative_Degradation'].isnull().sum()}")

# Conversión a el tipo de dato correcto de las columnas
df['Position'] = df['Position'].astype('int64')
df['Stint'] = df['Stint'].astype('int64')
df['Position_Change'] = df['Position_Change'].astype('int64')
df['Cumulative_Degradation'] = df['Cumulative_Degradation'].round(3)

print("\n Tipos de datos convertidos correctamente")
print(df.dtypes)

print("\nTipos de datos corregidos:")
print(f"Position: {df['Position'].dtype}")
print(f"Stint: {df['Stint'].dtype}")
print(f"Position_Change: {df['Position_Change'].dtype}")
print(f"Cumulative_Degradation: {df['Cumulative_Degradation'].dtype}")

# Últimas validaciones antes de guardar
print("=" * 60)
print("VALIDACIONES FINALES")
print("=" * 60)

# 1. Ultimas validaciones antes de guardar
print(f"\nNúmero total de nulos: {df.isnull().sum().sum()}")

print(f"\nRango de LapTime (s): {df['LapTime (s)'].min():.2f} - {df['LapTime (s)'].max():.2f}")
print(f"Rango de Position: {df['Position'].min()} - {df['Position'].max()}")
print(f"Rango de Cumulative_Degradation: {df['Cumulative_Degradation'].min():.3f} - {df['Cumulative_Degradation'].max():.3f}")


print("\nPrimeras 15 filas limpias:")
print(df.head(15))

#  Guardar el dataset limpio
df.to_csv(DATA_PROCESSED, index=False)
print(f"\n✓ ¡Dataset guardado con éxito en: {DATA_PROCESSED}!")
print(f"Forma del dataset limpio: {df.shape}")