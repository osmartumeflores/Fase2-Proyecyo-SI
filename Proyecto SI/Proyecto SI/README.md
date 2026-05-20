<<<<<<< HEAD
# Fase2-Proyecyo-SI
=======
# Proyecto SI — Estimador de Precios de Viviendas

Repositorio del proyecto de estimación de precios de viviendas (UCSM).

Contenido principal:
- `main.py` — API FastAPI + UI web simple
- `gui_estimador.py` — Interfaz gráfica `tkinter` con 3 métodos (árbol manual, SVM estático, k-NN desde CSV)
- `graficas.py` — Genera métricas y gráficas usando `housing_train.csv`
- `entrenar.py` / `entrenar_con_pipeline.py` — Scripts para entrenar modelos y guardar `.pkl`
- `prediccion_real.py` — Script independiente que entrena y predice usando las 5 variables principales
- `housing_train.csv`, `housing_test.csv` — datasets

Requisitos
---------
Instala dependencias (recomendado dentro de un virtualenv):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate
python -m pip install -r requirements.txt
```

Cómo ejecutar
-------------
- API web (FastAPI + Uvicorn):

```powershell
cd "Proyecto SI\Proyecto SI"
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
# abrir http://127.0.0.1:8000
```

- GUI (Tkinter):

```powershell
cd "Proyecto SI\Proyecto SI"
python gui_estimador.py
```

- Gráficas y métricas:

```powershell
python graficas.py
```

- Entrenar modelos (genera `mejor_modelo.pkl`):

```powershell
python entrenar.py
```

- Predicción con datos reales (script independiente):

```powershell
python prediccion_real.py --LotArea 9000 --YearBuilt 2005 --GrLivArea 1900 --FullBath 2 --BedroomAbvGr 3
```

Subir al repositorio remoto (GitHub)
----------------------------------
1. Inicializa git (si aún no lo hiciste):

```powershell
cd "Proyecto SI\Proyecto SI"
git init
git add .
git commit -m "Initial commit: proyecto estimador de viviendas"
```

2. Crea un repositorio en GitHub (web) o usa `gh` CLI:

```powershell
# con GitHub CLI
gh repo create <usuario>/<repo-name> --public --source=. --remote=origin
```

3. Empuja los cambios:

```powershell
git push -u origin main
```

Notas
-----
- El archivo `.gitignore` excluye modelos `.pkl` por defecto; si quieres versionar un modelo, elimina la regla correspondiente.
- Asegúrate de no subir datos privados.

Si quieres, puedo:
- crear y ejecutar los comandos de `git` aquí (necesitaré tu confirmación y credenciales/`gh` configurado),
- o guiarte paso a paso desde tu terminal para crear el repo remoto y hacer `push`.
>>>>>>> fbd7442 (Initial commit: proyecto estimador de viviendas)
