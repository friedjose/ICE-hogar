"""Parámetros del proyecto."""
import os
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("ICE_DATA_DIR", RAIZ / "datos-reto"))
OUT_DIR = RAIZ / "salidas"
EDA_DIR = OUT_DIR / "eda"
PERFILES_DIR = OUT_DIR / "perfiles"
CACHE_DIR = OUT_DIR / "cache"
MODELS_DIR = RAIZ / "models"

# Fecha en que se extrajeron facturación y mora (diccionario de datos)
FECHA_CORTE = pd.Timestamp("2026-09-14")

# Franja de punta (6-10 p. m.). Ajústala si EPM define otra.
PUNTA_H = [18, 19, 20, 21]

# Días de tolerancia para considerar "tardío" un pago
GRACIA_DIAS = 30
GRACIA_HIST = 5  

BANDAS = {
    "madrugada": [0, 1, 2, 3, 4],
    "manana": [5, 6, 7, 8, 9],
    "dia": list(range(10, 18)),
    "punta": PUNTA_H,
    "noche": [h for h in (22, 23) if h not in PUNTA_H],
}

# Variables que entran al K-Means (compactas: con 22 hogares, pocas y claras)
VARS_CLUSTER = [
    "kwh_dia_log",   # nivel de consumo (log)
    "base_ratio",    # carga permanente / consumo medio
    "pct_madrugada",
    "pct_manana",
    "pct_dia",
    "pct_punta",
    "pct_noche",
    "factor_carga",
    "ratio_finde",
    "cv_diario",
]

MORA_DIR = OUT_DIR / "mora"
ICE_DIR = OUT_DIR / "ice"
PORTAFOLIO_DIR = OUT_DIR / "portafolio"
FICHAS_DIR = OUT_DIR / "fichas"
NINO_DIR = OUT_DIR / "elnino"

# ---------------------------------------------------------------- mora
MODELO_MORA = "logistica"   # modelo que alimenta el ICE: logistica | arbol | bosque
MORA_SPLITS = 5             # folds de GroupKFold (por hogar)
MORA_ULTIMAS = 6            # p_mora del hogar = media OOF de sus últimas N facturas

# ----------------------------------------------------------------- ICE
SUBINDICES = ["base", "punta", "regularidad", "tecnica", "pago"]
# A) pesos por criterio de negocio (prioridad El Niño: punta y carga base)
PESOS_NEGOCIO = {"base": 0.25, "punta": 0.30, "regularidad": 0.10, "tecnica": 0.10, "pago": 0.25}
# B) AHP: comparaciones por pares (escala de Saaty) de la fila contra la columna
AHP_PARES = {
    ("punta", "base"): 2, ("punta", "pago"): 1, ("punta", "regularidad"): 3, ("punta", "tecnica"): 3,
    ("base", "pago"): 1, ("base", "regularidad"): 2, ("base", "tecnica"): 2,
    ("pago", "regularidad"): 2, ("pago", "tecnica"): 2,
    ("regularidad", "tecnica"): 1,
}
# negocio | ahp | entropia | hibrido (promedio de ahp y entropia).
# Por defecto AHP: pesos justificables y consistentes. La entropía premia la dispersión (no la
# importancia) y sirve como contraste en la sensibilidad, no como pesos finales.
ICE_METODO = "ahp"
SENS_SIMULACIONES = 1000
SENS_VARIACION = 0.10       # ±10 % relativo sobre cada peso

# ----------------------------------------------------------- portafolio
TARIFA_DEFECTO = 850.0      # COP/kWh si un hogar no tiene tarifa observada (SUPUESTO)
P_MORA_ALTO = 0.35          # umbral para considerar riesgo de pago alto
TOPE_AHORRO_TOTAL = 0.40    # el ahorro combinado de 3 productos no pasa de 40 % del consumo
# Supuestos de ahorro y adopción por producto (DECLÁRALOS en el pitch y ajústalos)
PRODUCTOS = {
    "EFICIENCIA":        dict(adopcion=0.60, red_base=0.20, red_resto=0.03),
    "SOLAR":             dict(adopcion=0.15, cobertura_dia=0.70),
    "SOLAR_BATERIAS":    dict(adopcion=0.08, cobertura=0.80, red_punta=0.60),
    "SOLAR_COMUNITARIA": dict(adopcion=0.40, ahorro_total=0.05, red_punta=0.15),
    "EPM_A_TU_PUERTA":   dict(adopcion=0.35, ahorro_total=0.02, red_punta=0.02),
    "PREPAGO":           dict(adopcion=0.30, ahorro_total=0.03, red_punta=0.03),
}

# -------------------------------------------------------------- El Niño
N_CLIENTES_EPM = 100_000  # SUPUESTO: reemplazar por la cifra oficial de clientes residenciales
FACTOR_COINCIDENCIA = 0.85  # no todos los hogares reducen a la vez en la punta
ESCENARIOS = {"conservador": 0.5, "base": 1.0, "optimista": 1.5}   # multiplicador de adopción
ALZAS = {"moderada": 0.10, "severa": 0.20}   # alza de tarifa por El Niño
SENS_MORA = 3.0             # +10 % en la factura => +30 % relativo en la prob. de mora (SUPUESTO)
UMBRAL_RIESGO = 0.35        # p_mora ajustada a partir de la cual el hogar está "en riesgo"

K_RANGO = (2, 6)       # rango de K a evaluar
K_SEMILLAS = 10        # semillas para medir estabilidad
RANDOM_STATE = 42


def crear_carpetas():
    for d in (
        OUT_DIR, EDA_DIR, PERFILES_DIR, CACHE_DIR,
        MORA_DIR, ICE_DIR, PORTAFOLIO_DIR,
        FICHAS_DIR, NINO_DIR, MODELS_DIR
    ):
        d.mkdir(parents=True, exist_ok=True)
