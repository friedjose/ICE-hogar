"""EDA: figuras y tablas de calidad. Todo se guarda en salidas/eda/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

DIAS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]


def _guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(C.EDA_DIR / nombre, dpi=130)
    plt.close(fig)


def curva_promedio(cons):
    curva = cons.groupby("hora").cons.mean()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(curva.index, curva.values, marker="o")
    ax.axvspan(min(C.PUNTA_H) - .5, max(C.PUNTA_H) + .5, color="orange", alpha=.15, label="Punta")
    ax.set_xticks(range(0, 24, 2))
    ax.set(xlabel="Hora", ylabel="kWh por hora", title="Consumo promedio por hora (todos los hogares)")
    ax.legend(); ax.grid(alpha=.3)
    _guardar(fig, "01_curva_promedio.png")


def heatmap_hogar_hora(hogares):
    cols = [f"perfil_h{h:02d}" for h in range(24)]
    M = hogares.set_index("id_service")[cols].values * 100
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(M, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(range(len(hogares))); ax.set_yticklabels(hogares.id_service)
    ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("Hora")
    ax.set_title("Perfil 24 h por hogar (% del consumo diario en cada hora)")
    fig.colorbar(im, label="%")
    _guardar(fig, "02_heatmap_hogar_hora.png")


def heatmap_dia_hora(cons):
    p = cons.pivot_table(index="dow", columns="hora", values="cons", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(10, 3.5))
    im = ax.imshow(p.values, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(range(7)); ax.set_yticklabels(DIAS)
    ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("Hora")
    ax.set_title("Consumo promedio por día de la semana y hora (kWh)")
    fig.colorbar(im, label="kWh")
    _guardar(fig, "03_heatmap_dia_hora.png")


def consumo_mensual(cons):
    m = cons.groupby(["id_service", "mes"]).cons.sum().unstack()
    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(m.values, aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(m))); ax.set_yticklabels(m.index)
    ax.set_xticks(range(len(m.columns))); ax.set_xticklabels([str(c) for c in m.columns], rotation=70)
    ax.set_title("kWh por mes y hogar (los meses de borde pueden estar incompletos)")
    fig.colorbar(im, label="kWh")
    _guardar(fig, "04_consumo_mensual.png")


def distribucion_diaria(cons):
    d = cons.groupby(["id_service", "dia"]).cons.sum().reset_index()
    orden = d.groupby("id_service").cons.median().sort_values().index
    datos = [d.loc[d.id_service == h, "cons"].values for h in orden]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.boxplot(datos, showfliers=False)  # sin 'labels': el nombre cambió entre versiones
    ax.set_xticks(range(1, len(orden) + 1)); ax.set_xticklabels(orden)
    ax.set(ylabel="kWh por día", title="Distribución del consumo diario por hogar")
    plt.setp(ax.get_xticklabels(), rotation=70)
    _guardar(fig, "05_distribucion_diaria.png")


def cobertura_fig(cov):
    c = cov.sort_index()
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.bar(c.index, c.faltantes_pct)
    ax.set(ylabel="% horas faltantes", title="Cobertura de las lecturas horarias")
    plt.setp(ax.get_xticklabels(), rotation=70)
    _guardar(fig, "06_cobertura.png")


def facturas_fig(fact):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    fact.state.value_counts().plot.bar(ax=axs[0], title="Estado de la factura")
    fact.dias_atraso.dropna().plot.hist(ax=axs[1], bins=25, title="Días de atraso (negativo = anticipado)")
    fact.groupby("id_service").mora.mean().sort_values().plot.bar(
        ax=axs[2], title="% de facturas con mora por hogar")
    _guardar(fig, "07_facturas.png")


def correlaciones(hogares):
    cols = [c for c in hogares.select_dtypes("number").columns
            if not c.startswith("perfil_h") and hogares[c].nunique() > 1]
    corr = hogares[cols].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols, fontsize=7)
    ax.set_title("Correlación entre variables por hogar")
    fig.colorbar(im)
    _guardar(fig, "08_correlaciones.png")
    return corr


def cons_vs_factura(cons, fact):
    """Compara kWh medidos vs facturados con distintos rezagos (¿a qué mes corresponde cada factura?)."""
    mens = cons.groupby(["id_service", "mes"]).cons.sum().rename("kwh_med").reset_index()
    res = []
    for lag in (0, 1, 2):
        t = fact[["id_service", "date", "kwh_mes"]].copy()
        t["mes"] = t.date.dt.to_period("M") - lag
        m = t.merge(mens, on=["id_service", "mes"])
        err = ((m.kwh_med - m.kwh_mes).abs() / m.kwh_mes.replace(0, np.nan)).median()
        res.append(dict(rezago_meses=lag, n_cruces=len(m), error_relativo_mediano=round(err, 3)))
    return pd.DataFrame(res)


def correr_eda(etl, hogares):
    C.crear_carpetas()
    cons, fact = etl["cons"], etl["fact"]
    curva_promedio(cons)
    heatmap_hogar_hora(hogares)
    heatmap_dia_hora(cons)
    consumo_mensual(cons)
    distribucion_diaria(cons)
    cobertura_fig(etl["cobertura"])
    facturas_fig(fact)
    correlaciones(hogares)
    etl["cobertura"].to_csv(C.EDA_DIR / "cobertura_consumos.csv")
    rez = cons_vs_factura(cons, fact)
    rez.to_csv(C.EDA_DIR / "consumo_vs_factura.csv", index=False)
    resumen = hogares.drop(columns=[c for c in hogares if c.startswith("perfil_h")]).describe().T
    resumen.to_csv(C.EDA_DIR / "resumen_variables.csv")
    print("\n=== EDA ===")
    print("Figuras y tablas en", C.EDA_DIR)
    print("Consumo medido vs facturado (error relativo mediano por rezago):\n", rez.to_string(index=False))
    print("\nEtiqueta de mora (B = tarde o vencida):\n", fact.mora.value_counts(dropna=False).to_string())
    print("Mora oficial (A = vencida sin pagar):", int(fact.mora_oficial.sum()))
