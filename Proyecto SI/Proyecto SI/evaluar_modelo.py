import pandas as pd
import joblib

modelo = joblib.load('mejor_modelo.pkl')
df_test = pd.read_csv('housing_test.csv')

# Solo usamos las columnas que el modelo conoce
X_test = df_test[modelo.feature_names_in_]

# Predecimos
predicciones = modelo.predict(X_test)

# Guardamos las predicciones en un archivo nuevo
df_test['Precio_Predicho'] = predicciones
df_test.to_csv('resultados_test.csv', index=False)
print("¡Predicciones guardadas en 'resultados_test.csv'!")