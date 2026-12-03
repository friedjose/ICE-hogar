"""ETL: carga, calidad, parseo de facturas, etiqueta de mora e historial de pago."""
import ast
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

NUM_CONS = ["cons", "injec", "reactive_in", "reactive_in_ex", "reactive_cap",
            "reactive_ex", "ia", "ib", "ic", "va", "vb", "vc"]

TIPOS = ["energia_activa", "subsidio", "contribucion", "alumbrado", "impuesto_seguridad",
         "intereses_mora", "reactiva_exceso", "excedentes_autogen", "comercializacion_exc",
         "ajuste", "saldo_favor", "otro"]


# ----------------------------------------------------------------- carga
def cargar_raw(data_dir=None):
    d = Path(data_dir or C.DATA_DIR)
    return dict(
        cons=pd.read_csv(d / "consumos.csv", parse_dates=["date"]),
        fact=pd.read_csv(d / "facturas.csv",
                         parse_dates=["date", "date_expiration", "date_payment"]),
        mora=pd.read_csv(d / "dias_mora.csv", parse_dates=["due_date"]),
        puente=pd.read_csv(d / "fecha_pago.csv"),
        cuentas=pd.read_csv(d / "cuentas.csv"),
    )


# ------------------------------------------------------------- consumos
def limpiar_consumos(cons):
    """Quita duplicados, marca lecturas imposibles como NaN y agrega campos de tiempo."""
    diag = {"filas_entrada": len(cons)}
    diag["duplicados"] = int(cons.duplicated(["id_service", "date"]).sum())
    cons = (cons.drop_duplicates(["id_service", "date"])
                .sort_values(["id_service", "date"]).reset_index(drop=True))

    cov = cons.groupby("id_service")["date"].agg(n="size", ini="min", fin="max")
    cov["esperadas"] = ((cov.fin - cov.ini) / pd.Timedelta(hours=1)).astype(int) + 1
    cov["faltantes_pct"] = (100 * (1 - cov.n / cov.esperadas)).round(2)

    diag["cons_negativo"] = int((cons.cons < 0).sum())
    diag["cons_cero"] = int((cons.cons == 0).sum())
    diag["nulos"] = {c: int(v) for c, v in cons[NUM_CONS].isna().sum().items() if v > 0}

    cons.loc[cons.cons < 0, "cons"] = np.nan
    for c in ("va", "vb", "vc"):
        cons.loc[cons[c] <= 0, c] = np.nan

    cons["hora"] = cons.date.dt.hour
    cons["dow"] = cons.date.dt.dayofweek
    cons["finde"] = cons.dow >= 5
    cons["mes"] = cons.date.dt.to_period("M")
    cons["dia"] = cons.date.dt.normalize()
    return cons, cov, diag


# ------------------------------------------------------------- facturas
def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()
    return re.sub(r"\s+", " ", s)


def _parse_lista(x):
    if pd.isna(x) or str(x).strip() in ("", "[]", "nan"):
        return []
    try:
        return ast.literal_eval(x)
    except Exception:
        return None


def _tipo(c):
    if c.startswith("ajuste"):
        return "ajuste"
    if c.startswith("comercializacion"):
        return "comercializacion_exc"
    if c.startswith("excedentes"):
        return "excedentes_autogen"
    if "energia reactiva" in c:
        return "reactiva_exceso"
    if c.startswith("energia activa"):
        return "energia_activa"
    if c.startswith("subsidio"):
        return "subsidio"
    if c.startswith("contribucion"):
        return "contribucion"
    if c.startswith("alumbrado"):
        return "alumbrado"
    if c.startswith("impuesto"):
        return "impuesto_seguridad"
    if c.startswith("interes"):
        return "intereses_mora"
    if c.startswith("saldo"):
        return "saldo_favor"
    return "otro"


def parsear_facturas(fact):
    """Convierte `concepts` y `platform_payments` en columnas c_* y variables de factura."""
    diag = {}
    fact = fact.reset_index(drop=True).copy()
    cl = fact.concepts.apply(_parse_lista)
    pl = fact.platform_payments.apply(_parse_lista)
    diag["fallos_concepts"] = int(cl.isna().sum())
    diag["fallos_platform"] = int(pl.isna().sum())
    fact["concepts_l"] = cl.apply(lambda x: x if isinstance(x, list) else [])
    fact["pagos_l"] = pl.apply(lambda x: x if isinstance(x, list) else [])

    filas = [{"idx": i, **c} for i, lst in fact.concepts_l.items() for c in lst]
    conc = pd.DataFrame(filas)
    conc["tipo"] = conc.concept.map(_norm).map(_tipo)
    diag["conceptos_otro"] = sorted(conc.loc[conc.tipo == "otro", "concept"].unique().tolist())

    tot = (conc.pivot_table(index="idx", columns="tipo", values="total", aggfunc="sum")
               .reindex(columns=TIPOS).fillna(0).add_prefix("c_"))
    ea = (conc[conc.tipo == "energia_activa"]
          .groupby("idx").agg(kwh_mes=("quantity", "sum"), tarifa_kwh=("unit_value", "mean")))
    fact = fact.join(tot).join(ea)
    for c in tot.columns:
        fact[c] = fact[c].fillna(0)

    fact["peso_subsidio"] = np.where(fact.c_energia_activa > 0,
                                     -fact.c_subsidio / fact.c_energia_activa, np.nan)
    fact["usa_pse"] = fact.pagos_l.map(len) > 0
    # El archivo no trae estrato: se infiere del ajuste tarifario (supuesto a declarar)
    fact["perfil_tarifario"] = np.select(
        [fact.c_subsidio < 0, fact.c_contribucion > 0],
        ["subsidiado_1_3", "contribuyente_5_6"], default="neutro_4")
    return fact, conc, diag


# ----------------------------------------------------------------- mora
def unir_mora(fact, mora, puente):
    """Cruza dias_mora con facturas por hogar + fecha de vencimiento (via fecha_pago.csv)."""
    diag = {}
    mora_h = (mora.merge(puente, on="id_bill", how="left")
                  .rename(columns={"due_date": "date_expiration", "days": "dias_mora_corte"}))
    diag["mora_total"] = len(mora)
    diag["mora_sin_hogar"] = int(mora_h.id_service.isna().sum())
    fact = fact.merge(mora_h[["id_service", "date_expiration", "id_bill", "dias_mora_corte"]],
                      on=["id_service", "date_expiration"], how="left")
    fact["en_mora_corte"] = fact.dias_mora_corte.notna()
    diag["mora_cruzada"] = int(fact.en_mora_corte.sum())

    fact["exigible"] = fact.date_expiration < C.FECHA_CORTE
    fact["pagada"] = fact.date_payment.notna()
    fact["dias_atraso"] = np.where(
        fact.pagada, (fact.date_payment - fact.date_expiration).dt.days,
        np.where(fact.exigible, (C.FECHA_CORTE - fact.date_expiration).dt.days, np.nan))

    # Etiqueta B: 1 = pagó tarde o sigue vencida; 0 = a tiempo; NaN = aún no vence / cancelada
    tarde = fact.dias_atraso > C.GRACIA_DIAS
    fact["mora"] = np.where(fact.pagada, tarde.astype(float),
                            np.where(fact.exigible & tarde, 1.0, np.nan))
    fact.loc[fact.state.astype(str).str.lower() == "cancelada", "mora"] = np.nan
    # Etiqueta A (oficial): sigue vencida sin pagar a la fecha de corte
    fact["mora_oficial"] = fact.en_mora_corte.astype(int)
    return fact, diag


def historial_pago(fact):
    """Historial por factura usando solo lo conocido el día de su emisión (sin fuga)."""
    hist = {}
    for _, g in fact.groupby("id_service"):
        g = g.sort_values("date")
        for i, r in g.iterrows():
            prev = g[g.date_expiration < r.date]
            emit = g[g.date < r.date]
            if prev.empty:
                at = np.array([])
            else:
                conocido = prev.date_payment.notna() & (prev.date_payment <= r.date)
                at = np.where(conocido,
                              (prev.date_payment - prev.date_expiration).dt.days,
                              (r.date - prev.date_expiration).dt.days)
                at = np.clip(at.astype(float), 0, None)
            hist[i] = dict(
                n_prev=len(prev),
                atraso_medio_prev=at.mean() if len(at) else 0.0,
                atraso_max_prev=at.max() if len(at) else 0.0,
                n_tardias_prev=int((at > C.GRACIA_HIST).sum()) if len(at) else 0,
                ult_atraso=at[-1] if len(at) else 0.0,
                interes_prev=int(emit.c_intereses_mora.iloc[-1] > 0) if len(emit) else 0,
                var_valor_prev=(r.payment_value / emit.payment_value.iloc[-1] - 1)
                if len(emit) and emit.payment_value.iloc[-1] else 0.0,
            )
    return fact.join(pd.DataFrame.from_dict(hist, orient="index"))


# ------------------------------------------------------------ orquestador
def correr_etl(data_dir=None):
    raw = cargar_raw(data_dir)
    cons, cov, d_cons = limpiar_consumos(raw["cons"])
    fact, conc, d_fact = parsear_facturas(raw["fact"])
    fact, d_mora = unir_mora(fact, raw["mora"], raw["puente"])
    fact = historial_pago(fact)
    diag = {"consumos": d_cons, "facturas": d_fact, "mora": d_mora,
            "filas": {k: len(v) for k, v in raw.items()}}
    return dict(cons=cons, cobertura=cov, fact=fact, conc=conc,
                cuentas=raw["cuentas"], diag=diag)


def imprimir_diag(diag):
    print("\n=== DIAGNÓSTICO ETL ===")
    print("Filas por archivo:", diag["filas"])
    print("Consumos:", diag["consumos"])
    print("Facturas:", diag["facturas"])
    print("Mora:", diag["mora"])
