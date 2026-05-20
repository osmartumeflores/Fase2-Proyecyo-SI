import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score

print("1. Cargando datos de housing_train.csv...")
train_df = pd.read_csv('housing_train.csv')

# Definir la columna que queremos predecir
target_column = 'SalePrice' 

# Separar variables y quitar la columna 'Id' que no sirve para predecir
X = train_df.drop(columns=[target_column, 'Id'])
y = train_df[target_column]

# Separar 80% para entrenar y 20% para validar internamente
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Identificar columnas numéricas y de texto
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object']).columns

# Configurar la limpieza automática de datos (Pipelines)
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='NA')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Definir los 3 modelos que exige la rúbrica
modelos = {
    "K-Vecinos Más Cercanos (KNN)": KNeighborsRegressor(n_neighbors=5),
    "Árbol de Decisión": DecisionTreeRegressor(random_state=42),
    "Máquinas de Soporte Vectorial (SVR)": SVR(kernel='linear')
}

mejor_r2 = -1
mejor_pipeline = None
mejor_nombre = ""

print("\n2. Evaluando Modelos...")
for nombre, algoritmo in modelos.items():
    pipeline_completo = Pipeline(steps=[('preprocessor', preprocessor),
                                       ('model', algoritmo)])
    
    # Entrenar algoritmo
    pipeline_completo.fit(X_train, y_train)
    
    # Validar algoritmo
    predicciones = pipeline_completo.predict(X_val)
    r2 = r2_score(y_val, predicciones)
    
    print(f"   > {nombre} -> R2 Score: {r2:.4f}")
    
    if r2 > mejor_r2:
        mejor_r2 = r2
        mejor_pipeline = pipeline_completo
        mejor_nombre = nombre

print(f"\n3. El mejor modelo fue: {mejor_nombre} ({mejor_r2:.4f})")

# Exportar el ganador para que la API lo pueda usar
if mejor_pipeline is not None:
    joblib.dump(mejor_pipeline, 'mejor_modelo.pkl')
    print("   ¡Archivo 'mejor_modelo.pkl' generado con éxito!")