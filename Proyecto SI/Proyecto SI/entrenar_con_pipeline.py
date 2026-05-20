import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsRegressor
import joblib

# 1. Cargar datos
df = pd.read_csv('housing_train.csv')
X = df.drop('SalePrice', axis=1)
y = df['SalePrice']

# 2. Definir qué hacer con cada tipo de dato (como hace RapidMiner)
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object']).columns

# 3. Crear el Pipeline (Esto equivale a tus bloques de RapidMiner)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), numeric_features),
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value='missing')), ('onehot', OneHotEncoder(handle_unknown='ignore'))]), categorical_features)
    ])

# 4. Crear el modelo final
modelo_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', KNeighborsRegressor(n_neighbors=5))
])

# 5. Entrenar
modelo_pipeline.fit(X, y)

# 6. Guardar
joblib.dump(modelo_pipeline, 'modelo_tipo_rapidminer.pkl')
print("Modelo guardado con Pipeline profesional.")