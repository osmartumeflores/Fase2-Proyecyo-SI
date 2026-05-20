import pandas as pd

# Cargar el dataset
df = pd.read_csv('housing_train.csv')

# Buscar el valor mínimo en la columna 'SalePrice'
precio_minimo = df['SalePrice'].min()

# Mostrar el resultado
print(f"El precio más bajo en el dataset es: ${precio_minimo:,.2f} USD")