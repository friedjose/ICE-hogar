"""Punto de entrada.  Uso:  python -m ice.main <etapa> [--data-dir RUTA] [--k N] [--force]
                                              [--modelo logistica|arbol|bosque]
                                              [--pesos negocio|ahp|entropia|hibrido]

Etapas (en orden):  etl | eda | perfiles | mora | ice | portafolio | elnino | todo
Cada etapa lee lo que dejaron las anteriores en salidas/ (si falta algo, te dice cuál correr).
"""
import argparse
import pickle

import pandas as pd

from . import config as C
from .eda import correr_eda
from .elnino import correr_elnino
from .etl import correr_etl, imprimir_diag
from .features import construir_hogares
from .ice import correr_ice
from .mora import correr_mora
from .perfiles import correr_perfiles
from .portafolio import correr_portafolio

CACHE = C.CACHE_DIR / "etl.pkl"
ETAPAS = ["etl", "eda", "perfiles", "mora", "ice", "portafolio", "elnino"]


def obtener_etl(data_dir=None, force=False):
    C.crear_carpetas()
    if CACHE.exists() and not force:
        print("Usando ETL en caché (usa --force para recalcular)")
        return pickle.loads(CACHE.read_bytes())
    etl = correr_etl(data_dir)
    imprimir_diag(etl["diag"])
    CACHE.write_bytes(pickle.dumps(etl))
    return etl


def obtener_hogares(etl):
    h = construir_hogares(etl["cons"], etl["fact"], etl["cuentas"])
    h.to_csv(C.OUT_DIR / "hogares_variables.csv", index=False)
    cols = ["id_service", "id_account", "date", "date_expiration", "date_payment", "state",
            "payment_value", "kwh_mes", "tarifa_kwh", "peso_subsidio", "perfil_tarifario",
            "c_intereses_mora", "c_reactiva_exceso", "usa_pse", "dias_atraso", "en_mora_corte",
            "mora_oficial", "exigible", "mora", "n_prev", "atraso_medio_prev", "atraso_max_prev",
            "n_tardias_prev", "ult_atraso", "interes_prev", "var_valor_prev"]
    etl["fact"][cols].to_csv(C.OUT_DIR / "facturas_modelo.csv", index=False)
    return h


def _leer(nombre, etapa):
    ruta = C.OUT_DIR / nombre
    if not ruta.exists():
        raise SystemExit(f"Falta {ruta.name}: corre antes la etapa '{etapa}'.")
    return pd.read_csv(ruta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("etapa", choices=ETAPAS + ["todo"])
    p.add_argument("--data-dir", default=None)
    p.add_argument("--k", type=int, default=None, help="forzar número de clusters")
    p.add_argument("--force", action="store_true", help="recalcular el ETL")
    p.add_argument("--modelo", default=None, choices=["logistica", "arbol", "bosque"])
    p.add_argument("--pesos", default=None, choices=["negocio", "ahp", "entropia", "hibrido"])
    a = p.parse_args()
    todo = a.etapa == "todo"

    etl = obtener_etl(a.data_dir, a.force or a.etapa in ("etl", "todo"))
    hogares = obtener_hogares(etl)
    print(f"\nTabla de hogares: {hogares.shape} -> {C.OUT_DIR / 'hogares_variables.csv'}")

    if a.etapa == "eda" or todo:
        correr_eda(etl, hogares)
    if a.etapa == "perfiles" or todo:
        seg, _ = correr_perfiles(hogares, a.k)
    if a.etapa == "mora" or todo:
        mora_h, _ = correr_mora(etl["fact"], hogares, a.modelo)
    if a.etapa in ("ice", "portafolio", "elnino") or todo:
        seg = _leer("segmentos.csv", "perfiles") if not todo else seg
        mora_h = _leer("mora_hogares.csv", "mora") if not todo else mora_h
    if a.etapa == "ice" or todo:
        ice_t, _, _ = correr_ice(hogares, mora_h, seg, a.pesos)
    if a.etapa in ("portafolio", "elnino"):
        ice_t = _leer("ice_tabla.csv", "ice")
    if a.etapa == "portafolio" or todo:
        top, h = correr_portafolio(hogares, ice_t, mora_h)
    if a.etapa == "elnino":
        from .portafolio import base_hogares
        ruta = C.PORTAFOLIO_DIR / "portafolio_largo.csv"
        if not ruta.exists():
            raise SystemExit("Falta portafolio_largo.csv: corre antes la etapa 'portafolio'.")
        top = pd.read_csv(ruta)
        h = base_hogares(hogares, ice_t, mora_h)
    if a.etapa == "elnino" or todo:
        correr_elnino(h, top)


if __name__ == "__main__":
    main()
