from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(title="Sistema Inmobiliario Profesional - UCSM")

# Configuración CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Cargar el modelo que incluye el Pipeline (Preprocesamiento + KNN)
try:
    # Asegúrate de que el archivo se llame así
    modelo = joblib.load(os.path.join(BASE_DIR, 'modelo_tipo_rapidminer.pkl'))
    print("Pipeline profesional cargado correctamente.")
except Exception as e:
    print(f"Error al cargar el modelo: {e}")

# Esquema de datos para el formulario
class ViviendaInput(BaseModel):
    LotArea: int
    OverallQual: int
    GrLivArea: int
    BedroomAbvGr: int
    GarageCars: int

@app.post("/predecir")
async def predecir_precio(datos: ViviendaInput):
    try:
        # Convertimos a DataFrame
        input_data = pd.DataFrame([datos.dict()])
        
        # IMPORTANTE: Como el modelo es un Pipeline, no necesitamos rellenar 
        # manualmente las columnas. El pipeline lo hace solo al llamar a .predict()
        prediccion = modelo.predict(input_data)
        
        return {"precio_estimado": float(prediccion[0])}
    
    except Exception as e:
        # Esto te ayudará a ver si falta algún campo que el pipeline espera
        return {"error": f"Detalle técnico: {str(e)}"}

# Interfaz Web
@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <!DOCTYPE html>
    <html lang="es">
    <head>
        <meta charset="UTF-8">
        <title>Estimador Inmobiliario IA</title>
        <style>
            body { font-family: 'Segoe UI', sans-serif; background: #f8fafc; display: flex; justify-content: center; padding-top: 50px; }
            .card { background: white; padding: 2.5rem; border-radius: 12px; box-shadow: 0 10px 15px -3px rgba(0,0,0,0.1); width: 400px; }
            input { width: 100%; padding: 12px; margin: 10px 0; border: 1px solid #e2e8f0; border-radius: 6px; box-sizing: border-box; }
            button { width: 100%; padding: 14px; background: #2563eb; color: white; border: none; border-radius: 6px; cursor: pointer; font-size: 1rem; font-weight: 600; }
            #resultado { margin-top: 25px; padding: 18px; background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 6px; text-align: center; color: #166534; font-size: 1.3rem; display: none; }
        </style>
    </head>
    <body>
        <div class="card">
            <h2>Estimador IA</h2>
            <input type="number" id="LotArea" placeholder="Área del Lote (sqft)">
            <input type="number" id="OverallQual" placeholder="Calidad General (1-10)">
            <input type="number" id="GrLivArea" placeholder="Área Habitable (sqft)">
            <input type="number" id="BedroomAbvGr" placeholder="Dormitorios">
            <input type="number" id="GarageCars" placeholder="Espacios de Garaje">
            <button onclick="calcular()">Calcular Precio</button>
            <div id="resultado"></div>
        </div>

        <script>
            async function calcular() {
                const data = {
                    LotArea: parseInt(document.getElementById('LotArea').value),
                    OverallQual: parseInt(document.getElementById('OverallQual').value),
                    GrLivArea: parseInt(document.getElementById('GrLivArea').value),
                    BedroomAbvGr: parseInt(document.getElementById('BedroomAbvGr').value),
                    GarageCars: parseInt(document.getElementById('GarageCars').value)
                };

                const res = await fetch('/predecir', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(data)
                });
                const json = await res.json();
                const div = document.getElementById('resultado');
                
                if(json.error) { 
                    alert("Error: " + json.error); 
                } else { 
                    div.style.display = 'block';
                    div.innerText = "Precio Estimado: $" + json.precio_estimado.toLocaleString('en-US', {minimumFractionDigits: 2}); 
                }
            }
        </script>
    </body>
    </html>
    """