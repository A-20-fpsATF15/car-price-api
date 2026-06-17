"""
Entrena el modelo de regresión (XGBoost) y guarda el modelo + encoder en disco.
Ejecutar UNA sola vez localmente:  python entrenar_modelo.py
Genera: modelo.pkl, encoder.pkl y columnas.pkl
"""
import pandas as pd
import joblib
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor

# 1. Cargar dataset
data = pd.read_csv('car_web_scraped_dataset.csv')

# 2. Limpieza de columnas numéricas
data['miles'] = data['miles'].str.replace(' miles', '', regex=False)
data['miles'] = data['miles'].str.replace(',', '', regex=False).astype(float)

data['price'] = data['price'].str.replace('$', '', regex=False)
data['price'] = data['price'].str.replace(',', '', regex=False).astype(float)

# 3. Codificar variables categóricas
cat_columns = ['name', 'color', 'condition']
encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
data[cat_columns] = encoder.fit_transform(data[cat_columns])

# 4. Separar X / y
X = data.drop('price', axis=1)
y = data['price']

# 5. Entrenar el modelo (XGBoost — mejor MAE en la comparación)
modelo = XGBRegressor(n_estimators=100, random_state=42, verbosity=0)
modelo.fit(X, y)

# 6. Guardar modelo, encoder y orden de columnas
joblib.dump(modelo, 'modelo.pkl')
joblib.dump(encoder, 'encoder.pkl')
joblib.dump(list(X.columns), 'columnas.pkl')

print("Modelo XGBoost entrenado y guardado: modelo.pkl, encoder.pkl, columnas.pkl")