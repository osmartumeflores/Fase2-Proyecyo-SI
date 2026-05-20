"""
Métricas y Gráficas – Estimador de Precios de Viviendas
Genera 4 gráficas comparativas de los 3 algoritmos sobre housing_train.csv
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.svm import LinearSVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

warnings.filterwarnings('ignore')

# ── Configuración global de estilo ────────────────────────────────
plt.rcParams.update({
    'font.family': 'Segoe UI',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titlesize': 11,
    'axes.labelsize': 9,
    'figure.facecolor': '#f8fafc',
    'axes.facecolor': '#ffffff',
})

COLORES = {
    'Árbol de Decisión': '#059669',
    'SVM': '#2563eb',
    'k-NN (k=5)':        '#dc2626',
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ── Carga y preparación de datos ─────────────────────────────────
def cargar_datos():
    path = os.path.join(BASE_DIR, 'housing_train.csv')
    df = pd.read_csv(path)
    features = ['LotArea', 'YearBuilt', 'GrLivArea', 'FullBath', 'BedroomAbvGr']
    X = df[features].fillna(df[features].median())
    y = df['SalePrice']
    return X, y


# ── Entrenamiento y evaluación con validación cruzada ────────────
def evaluar_modelos(X, y):
    modelos = {
        'Árbol de Decisión': Pipeline([
            ('model', DecisionTreeRegressor(max_depth=5, random_state=42))
        ]),
        'SVM': Pipeline([
            ('scaler', StandardScaler()),
            ('model', LinearSVR(max_iter=5000, random_state=42))
        ]),
        'k-NN (k=5)': Pipeline([
            ('model', KNeighborsRegressor(n_neighbors=5))
        ]),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    resultados = {}

    print("\n  Evaluando modelos (validación cruzada 5-fold)...\n")
    for nombre, modelo in modelos.items():
        y_pred = cross_val_predict(modelo, X, y, cv=kf)
        mae  = mean_absolute_error(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        r2   = r2_score(y, y_pred)
        resultados[nombre] = {'y_pred': y_pred, 'MAE': mae, 'RMSE': rmse, 'R2': r2}
        print(f"  {nombre:<30}  MAE={mae:>10,.0f}  RMSE={rmse:>10,.0f}  R²={r2:.4f}")

    return resultados, modelos


# ══════════════════════════════════════════════════════════════════
#  GRÁFICA 1 – Comparación de métricas (barras agrupadas)
# ══════════════════════════════════════════════════════════════════
def grafica_metricas(resultados):
    nombres = list(resultados.keys())
    maes  = [resultados[n]['MAE']  for n in nombres]
    rmses = [resultados[n]['RMSE'] for n in nombres]
    r2s   = [resultados[n]['R2']   for n in nombres]
    colores = [COLORES[n] for n in nombres]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle('Comparación de Métricas – 3 Algoritmos', fontsize=13, fontweight='bold', y=1.02)

    for ax, vals, titulo, fmt in zip(
        axes,
        [maes, rmses, r2s],
        ['Error Absoluto Medio (MAE)', 'Error Cuadrático Medio (RMSE)', 'Coeficiente R²'],
        ['${:,.0f}', '${:,.0f}', '{:.4f}']
    ):
        barras = ax.bar(nombres, vals, color=colores, width=0.5, edgecolor='white', linewidth=1.5)
        ax.set_title(titulo, fontweight='bold')
        ax.set_xticks(range(len(nombres)))
        ax.set_xticklabels([n.replace(' ', '\n') for n in nombres], fontsize=8)
        for barra, val in zip(barras, vals):
            ax.text(barra.get_x() + barra.get_width() / 2,
                    barra.get_height() * 1.01,
                    fmt.format(val),
                    ha='center', va='bottom', fontsize=8, fontweight='bold')
        ax.set_ylim(0, max(vals) * 1.18)

    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════
#  GRÁFICA 2 – Precio predicho vs precio real
# ══════════════════════════════════════════════════════════════════
def grafica_predicho_vs_real(resultados, y):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle('Precio Predicho vs Precio Real por Algoritmo', fontsize=13, fontweight='bold', y=1.02)

    for ax, (nombre, datos) in zip(axes, resultados.items()):
        color = COLORES[nombre]
        y_pred = datos['y_pred']

        ax.scatter(y, y_pred, alpha=0.35, color=color, s=12, label='Casas')
        lim = [min(y.min(), y_pred.min()), max(y.max(), y_pred.max())]
        ax.plot(lim, lim, 'k--', lw=1.2, label='Predicción perfecta')

        ax.set_title(nombre, fontweight='bold', color=color)
        ax.set_xlabel('Precio Real (USD)')
        ax.set_ylabel('Precio Predicho (USD)')
        ax.legend(fontsize=7)

        r2 = datos['R2']
        ax.text(0.05, 0.92, f"R² = {r2:.4f}", transform=ax.transAxes,
                fontsize=9, color=color, fontweight='bold')

    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════
#  GRÁFICA 3 – Distribución de residuos (errores)
# ══════════════════════════════════════════════════════════════════
def grafica_residuos(resultados, y):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle('Distribución de Residuos (Error = Predicho − Real)', fontsize=13, fontweight='bold', y=1.02)

    for ax, (nombre, datos) in zip(axes, resultados.items()):
        color  = COLORES[nombre]
        errores = datos['y_pred'] - y.values

        ax.hist(errores, bins=40, color=color, alpha=0.75, edgecolor='white')
        ax.axvline(0, color='black', lw=1.5, linestyle='--', label='Error = 0')
        ax.axvline(errores.mean(), color='orange', lw=1.5, linestyle='-',
                   label=f'Media = ${errores.mean():,.0f}')

        ax.set_title(nombre, fontweight='bold', color=color)
        ax.set_xlabel('Error en USD')
        ax.set_ylabel('Frecuencia')
        ax.legend(fontsize=7)

    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════
#  GRÁFICA 4 – Visualización del Árbol de Decisión
# ══════════════════════════════════════════════════════════════════
def grafica_arbol(X, y):
    arbol = DecisionTreeRegressor(max_depth=4, random_state=42)
    arbol.fit(X, y)

    fig, ax = plt.subplots(figsize=(18, 7))
    fig.suptitle('Estructura del Árbol de Decisión (profundidad = 4)',
                 fontsize=13, fontweight='bold')

    plot_tree(
        arbol,
        feature_names=['LotArea', 'YearBuilt', 'GrLivArea', 'FullBath', 'BedroomAbvGr'],
        filled=True,
        rounded=True,
        fontsize=7,
        ax=ax,
        impurity=False,
        precision=0,
    )
    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════
#  GRÁFICA 5 – Importancia de variables (Árbol)
# ══════════════════════════════════════════════════════════════════
def grafica_importancia(X, y):
    arbol = DecisionTreeRegressor(max_depth=5, random_state=42)
    arbol.fit(X, y)

    features   = X.columns.tolist()
    importancias = arbol.feature_importances_
    orden = np.argsort(importancias)[::-1]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([features[i] for i in orden],
            [importancias[i] for i in orden],
            color='#059669', edgecolor='white')
    ax.set_title('Importancia de Variables – Árbol de Decisión', fontweight='bold')
    ax.set_xlabel('Importancia relativa')
    for i, v in enumerate(importancias[orden]):
        ax.text(v + 0.005, i, f'{v:.3f}', va='center', fontsize=8)
    plt.tight_layout()
    return fig


# ── Ejecución principal ───────────────────────────────────────────
def main():
    print("=" * 55)
    print("  MÉTRICAS Y GRÁFICAS – ESTIMADOR DE VIVIENDAS")
    print("=" * 55)

    X, y = cargar_datos()
    resultados, modelos = evaluar_modelos(X, y)

    print("\n  Generando gráficas...\n")

    fig1 = grafica_metricas(resultados)
    fig2 = grafica_predicho_vs_real(resultados, y)
    fig3 = grafica_residuos(resultados, y)
    fig4 = grafica_arbol(X, y)
    fig5 = grafica_importancia(X, y)

    print("  Mostrando ventanas de gráficas.")
    print("  Cierra las ventanas para terminar.\n")
    plt.show()


if __name__ == '__main__':
    main()
