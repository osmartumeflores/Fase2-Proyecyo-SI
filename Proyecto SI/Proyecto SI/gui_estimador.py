import tkinter as tk
from tkinter import messagebox
import csv
import math
import os
import subprocess
import sys

# ─────────────────────────────────────────────────────────────────
#  ALGORITMO 1 – Árbol de Decisión (condicionales anidados)
# ─────────────────────────────────────────────────────────────────
def arbol_decision(LotArea, YearBuilt, GrLivArea, FullBath, BedroomAbvGr):
    if GrLivArea > 1599:
        if GrLivArea > 3746:
            return 43148.50
        else:                               # 1599 < GrLivArea <= 3746
            if GrLivArea > 1997.5:
                if FullBath > 1.5:
                    return 12746.48
                else:
                    return 17164.72
            else:                           # 1599 < GrLivArea <= 1997.5
                if FullBath > 1.5:
                    return 15200.00
                else:
                    return 18500.00
    else:                                   # GrLivArea <= 1599
        if YearBuilt > 1980:
            if BedroomAbvGr > 2.5:
                return 14800.00
            else:
                return 11200.00
        else:
            if BedroomAbvGr > 2.5:
                return 9800.00
            else:
                return 7500.00


# ─────────────────────────────────────────────────────────────────
#  ALGORITMO 2 – SVM (ecuación lineal con pesos de RapidMiner)
# ─────────────────────────────────────────────────────────────────
def svm(LotArea, YearBuilt, GrLivArea, FullBath, BedroomAbvGr):
    return (LotArea      * 56.329  +
            YearBuilt    * 168.644 +
            GrLivArea    * 168.788 +
            FullBath     * 180.971 +
            BedroomAbvGr * 42.798  +
            180917.407)


# ─────────────────────────────────────────────────────────────────
#  ALGORITMO 3 – k-NN (k=5, distancia euclidiana)
# ─────────────────────────────────────────────────────────────────
def knn(LotArea, YearBuilt, GrLivArea, FullBath, BedroomAbvGr, k=5):
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'housing_train.csv')

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"No se encontró: {csv_path}")

    nueva_casa = [LotArea, YearBuilt, GrLivArea, FullBath, BedroomAbvGr]
    columnas   = ['LotArea', 'YearBuilt', 'GrLivArea', 'FullBath', 'BedroomAbvGr']
    distancias = []

    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for fila in reader:
            try:
                vecino = [float(fila[col]) for col in columnas]
                precio = float(fila['SalePrice'])
                dist   = math.sqrt(sum((a - b) ** 2 for a, b in zip(nueva_casa, vecino)))
                distancias.append((dist, precio))
            except (ValueError, KeyError):
                continue

    distancias.sort(key=lambda x: x[0])
    k_vecinos = distancias[:k]
    promedio  = sum(p for _, p in k_vecinos) / k
    return promedio


# ─────────────────────────────────────────────────────────────────
#  INTERFAZ GRÁFICA (tkinter)
# ─────────────────────────────────────────────────────────────────
class EstimadorApp:
    AZUL       = '#1d4ed8'
    AZUL_OSC   = '#1e3a8a'
    VERDE_BG   = '#f0fdf4'
    VERDE_TX   = '#166534'
    FONDO      = '#f1f5f9'
    BLANCO     = '#ffffff'
    GRIS_TX    = '#374151'
    GRIS_BORDE = '#cbd5e1'

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Estimador de Precios de Viviendas – IA")
        self.root.resizable(False, False)
        self.root.configure(bg=self.FONDO)
        self._build_ui()
        self.root.update_idletasks()
        self.root.geometry(f"{self.root.winfo_reqwidth()}x{self.root.winfo_reqheight()}")

    # ── construcción de la interfaz ──────────────────────────────
    def _build_ui(self):
        self._header()
        self._inputs()
        self._algoritmos()
        self._boton()
        self._resultado()

    def _header(self):
        hf = tk.Frame(self.root, bg=self.AZUL, pady=18)
        hf.pack(fill='x')
        tk.Label(hf, text="Estimador de Precios de Viviendas",
                 font=('Segoe UI', 17, 'bold'), fg='white', bg=self.AZUL).pack()
        tk.Label(hf, text="Sistema de Inteligencia Artificial  |  UCSM",
                 font=('Segoe UI', 9), fg='#bfdbfe', bg=self.AZUL).pack(pady=(2, 0))

    def _seccion(self, texto):
        tk.Label(self.main, text=texto,
                 font=('Segoe UI', 11, 'bold'),
                 bg=self.FONDO, fg=self.AZUL_OSC).pack(anchor='w', pady=(18, 6))

    def _inputs(self):
        self.main = tk.Frame(self.root, bg=self.FONDO, padx=35, pady=10)
        self.main.pack(fill='both')

        self._seccion("Datos de la Vivienda")

        campos = [
            ('LotArea',      'Área del Terreno (LotArea)',      'pies²  –  ej: 8450'),
            ('YearBuilt',    'Año de Construcción (YearBuilt)', 'ej: 2003'),
            ('GrLivArea',    'Área Habitable (GrLivArea)',       'pies²  –  ej: 1710'),
            ('FullBath',     'Baños Completos (FullBath)',       'ej: 2'),
            ('BedroomAbvGr', 'Dormitorios (BedroomAbvGr)',       'ej: 3'),
        ]

        self.entradas = {}
        for clave, etiqueta, hint in campos:
            fila = tk.Frame(self.main, bg=self.FONDO, pady=4)
            fila.pack(fill='x')

            tk.Label(fila, text=etiqueta,
                     font=('Segoe UI', 10), bg=self.FONDO, fg=self.GRIS_TX,
                     width=32, anchor='w').pack(side='left')

            entry = tk.Entry(fila, font=('Segoe UI', 11), width=18,
                             relief='solid', bd=1,
                             highlightbackground=self.GRIS_BORDE,
                             highlightcolor=self.AZUL,
                             highlightthickness=1)
            entry.pack(side='left', padx=(8, 0))

            tk.Label(fila, text=hint,
                     font=('Segoe UI', 8), bg=self.FONDO,
                     fg='#94a3b8').pack(side='left', padx=(6, 0))

            self.entradas[clave] = entry

    def _algoritmos(self):
        self._seccion("Seleccionar Algoritmo de Predicción")

        self.algoritmo = tk.StringVar(value='arbol')
        opciones = [
            ('arbol', '  Árbol de Decisión  (condicionales anidados)',       '#065f46'),
            ('svm',   '  SVM  (ecuación lineal con pesos RapidMiner)',        '#1e3a8a'),
            ('knn',   '  k-NN  (5 vecinos más cercanos – requiere CSV)',      '#7c2d12'),
        ]

        for valor, texto, color in opciones:
            tk.Radiobutton(self.main, text=texto,
                           variable=self.algoritmo, value=valor,
                           font=('Segoe UI', 10), bg=self.FONDO, fg=color,
                           selectcolor=self.BLANCO, activebackground=self.FONDO,
                           cursor='hand2').pack(anchor='w', pady=2)

    def _boton(self):
        btn = tk.Button(self.main, text="  Calcular Precio  ",
                        command=self._calcular,
                        font=('Segoe UI', 13, 'bold'),
                        bg=self.AZUL, fg='white',
                        pady=13, relief='flat', cursor='hand2',
                        activebackground='#1e40af', activeforeground='white')
        btn.pack(fill='x', pady=(22, 6))

        btn2 = tk.Button(self.main, text="  Ver Métricas y Gráficas  ",
                         command=self._abrir_graficas,
                         font=('Segoe UI', 10),
                         bg='#475569', fg='white',
                         pady=8, relief='flat', cursor='hand2',
                         activebackground='#334155', activeforeground='white')
        btn2.pack(fill='x', pady=(0, 14))

    def _resultado(self):
        self.res_frame = tk.Frame(self.main, bg=self.VERDE_BG,
                                  highlightbackground='#86efac',
                                  highlightthickness=2, pady=8)
        self.res_frame.pack(fill='x', pady=(0, 20))

        self.lbl_precio = tk.Label(self.res_frame, text="—",
                                   font=('Segoe UI', 20, 'bold'),
                                   bg=self.VERDE_BG, fg=self.VERDE_TX)
        self.lbl_precio.pack()

        self.lbl_algo = tk.Label(self.res_frame, text="Ingrese los datos y presione Calcular",
                                 font=('Segoe UI', 9), bg=self.VERDE_BG, fg='#4b5563')
        self.lbl_algo.pack(pady=(2, 0))

    # ── lógica del botón ─────────────────────────────────────────
    def _leer_entradas(self):
        nombres = {
            'LotArea':      'Área del Terreno',
            'YearBuilt':    'Año de Construcción',
            'GrLivArea':    'Área Habitable',
            'FullBath':     'Baños Completos',
            'BedroomAbvGr': 'Dormitorios',
        }
        valores = {}
        for clave, entry in self.entradas.items():
            texto = entry.get().strip()
            if not texto:
                messagebox.showwarning("Campo vacío",
                                       f"Por favor ingrese un valor para:\n{nombres[clave]}")
                entry.focus()
                return None
            try:
                valores[clave] = int(texto)
            except ValueError:
                messagebox.showerror("Valor inválido",
                                     f"'{nombres[clave]}' debe ser un número entero.\n"
                                     f"Valor ingresado: «{texto}»")
                entry.focus()
                return None
        return valores

    def _calcular(self):
        datos = self._leer_entradas()
        if datos is None:
            return

        alg  = self.algoritmo.get()
        try:
            if alg == 'arbol':
                precio     = arbol_decision(**datos)
                nombre_alg = "Árbol de Decisión"
            elif alg == 'svm':
                precio     = svm(**datos)
                nombre_alg = "SVM (Máquina de Vectores de Soporte)"
            else:
                precio     = knn(**datos)
                nombre_alg = "k-NN  (promedio de 5 vecinos más cercanos)"
        except FileNotFoundError as e:
            messagebox.showerror("Archivo no encontrado", str(e))
            return
        except Exception as e:
            messagebox.showerror("Error en el cálculo", str(e))
            return

        self.lbl_precio.config(text=f"Precio Estimado:  ${precio:,.2f} USD")
        self.lbl_algo.config(text=f"Algoritmo: {nombre_alg}")

    def _abrir_graficas(self):
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'graficas.py')
        subprocess.Popen([sys.executable, script])


# ─────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    root = tk.Tk()
    EstimadorApp(root)
    root.mainloop()
