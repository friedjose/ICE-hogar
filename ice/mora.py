"""Salud de pago: clasificación de mora (logística, árbol, bosque) validada por hogar."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pickle
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from . import config as C

# Solo información conocida el día que se emite la factura (sin usa_pse ni fechas de pago)
VARS_FACTURA = ["payment_value", "kwh_mes", "tarifa_kwh", "peso_subsidio",
                "c_intereses_mora", "c_reactiva_exceso"]
VARS_HIST = ["n_prev", "atraso_medio_prev", "atraso_max_prev", "n_tardias_prev",
             "ult_atraso", "interes_prev", "var_valor_prev"]
VARS_HOGAR = ["kwh_dia_prom", "pct_punta", "base_ratio", "factor_potencia", "cv_diario"]


def _modelos():
    imp = lambda: SimpleImputer(strategy="median")
    return {
        # sin class_weight: las probabilidades quedan en su escala real (alimentan el ICE)
        "logistica": make_pipeline(imp(), StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)),
        "arbol": make_pipeline(imp(), DecisionTreeClassifier(
            max_depth=3, min_samples_leaf=8, class_weight="balanced", random_state=C.RANDOM_STATE)),
        "bosque": make_pipeline(imp(), RandomForestClassifier(
            n_estimators=300, max_depth=4, min_samples_leaf=5, class_weight="balanced_subsample",
            random_state=C.RANDOM_STATE, n_jobs=-1)),
    }


def preparar_datos(fact, hogares):
    d = fact[fact.mora.notna()].copy()
    d = d.merge(hogares[["id_service"] + VARS_HOGAR], on="id_service", how="left")
    return d.sort_values(["id_service", "date"]).reset_index(drop=True)


def _oof(d, cols, modelo):
    X, y, g = d[cols], d.mora.astype(int), d.id_service
    oof = np.zeros(len(d))
    for tr, te in GroupKFold(min(C.MORA_SPLITS, g.nunique())).split(X, y, g):
        if y.iloc[tr].nunique() < 2:
            oof[te] = y.iloc[tr].mean()
            continue
        oof[te] = clone(modelo).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]
    return oof


def _metricas(d, p):
    y = d.mora.astype(int)
    m = dict(auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
             brier=brier_score_loss(y, p), prevalencia=y.mean(), n=len(y), positivos=int(y.sum()))
    of = d.mora_oficial.astype(int)
    m["auc_vs_oficial"] = roc_auc_score(of, p) if of.nunique() == 2 else np.nan
    return m


def evaluar(d):
    cols_a = VARS_FACTURA + VARS_HIST
    cols_b = cols_a + VARS_HOGAR
    modelos = _modelos()
    specs = {"logistica": ("logistica", cols_a), "arbol": ("arbol", cols_a),
             "bosque": ("bosque", cols_a), "logistica+hogar": ("logistica", cols_b),
             "bosque+hogar": ("bosque", cols_b)}
    oof, filas = {}, {}
    for nombre, (mod, cols) in specs.items():
        oof[nombre] = _oof(d, cols, modelos[mod])
        filas[nombre] = _metricas(d, oof[nombre])
    # referencia sin modelo: solo el atraso medio histórico
    base = d.atraso_medio_prev.fillna(0).values
    filas["baseline_atraso_previo"] = _metricas(d, base / (base.max() or 1))
    return pd.DataFrame(filas).T, oof, cols_a


def ajustar_final(d, cols, modelo):
    return clone(_modelos()[modelo]).fit(d[cols], d.mora.astype(int))


# ------------------------------------------------------------ interpretación
def interpretar(d, cols, modelo_final):
    C.crear_carpetas()
    y = d.mora.astype(int)
    # coeficientes estandarizados de la logística
    log = ajustar_final(d, cols, "logistica")
    coef = pd.Series(log[-1].coef_[0], index=cols).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    coef.plot.barh(ax=ax, color=["#c0392b" if v > 0 else "#2e7d32" for v in coef])
    ax.set(title="Logística: efecto sobre la prob. de mora (coef. estandarizado)")
    ax.axvline(0, color="k", lw=.6)
    fig.tight_layout(); fig.savefig(C.MORA_DIR / "02_coeficientes_logistica.png", dpi=130); plt.close(fig)
    coef.to_csv(C.MORA_DIR / "coeficientes_logistica.csv", header=["coef"])

    # árbol
    arb = ajustar_final(d, cols, "arbol")
    tree = arb[-1]
    reglas = export_text(tree, feature_names=cols)
    (C.MORA_DIR / "arbol_reglas.txt").write_text(reglas, encoding="utf-8")
    fig, ax = plt.subplots(figsize=(14, 6))
    plot_tree(tree, feature_names=cols, class_names=["a tiempo", "mora"], filled=True,
              rounded=True, fontsize=8, ax=ax)
    fig.tight_layout(); fig.savefig(C.MORA_DIR / "03_arbol.png", dpi=130); plt.close(fig)

    # importancias del bosque
    bos = ajustar_final(d, cols, "bosque")
    imp = pd.Series(bos[-1].feature_importances_, index=cols).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    imp.plot.barh(ax=ax, title="Bosque aleatorio: importancia de variables")
    fig.tight_layout(); fig.savefig(C.MORA_DIR / "04_importancias_bosque.png", dpi=130); plt.close(fig)
    return reglas


def fig_curvas(d, oof):
    y = d.mora.astype(int)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for n, p in oof.items():
        fpr, tpr, _ = roc_curve(y, p)
        axs[0].plot(fpr, tpr, label=f"{n} ({roc_auc_score(y, p):.2f})")
        pr, rc, _ = precision_recall_curve(y, p)
        axs[1].plot(rc, pr, label=f"{n} ({average_precision_score(y, p):.2f})")
    axs[0].plot([0, 1], [0, 1], "k--", lw=.7)
    axs[0].set(title="ROC (predicciones fuera de muestra, por hogar)", xlabel="FPR", ylabel="TPR")
    axs[1].axhline(y.mean(), color="k", ls="--", lw=.7)
    axs[1].set(title="Precisión-Recall", xlabel="Recall", ylabel="Precisión")
    for a in axs:
        a.legend(fontsize=7); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(C.MORA_DIR / "01_curvas_validacion.png", dpi=130); plt.close(fig)


# ------------------------------------------------------------- orquestador
def correr_mora(fact, hogares, modelo=None):
    C.crear_carpetas()
    modelo = modelo or C.MODELO_MORA
    d = preparar_datos(fact, hogares)
    y = d.mora.astype(int)
    print("\n=== MORA (clasificación) ===")
    print(f"Facturas modelables: {len(d)} | con mora (B): {int(y.sum())} "
          f"({y.mean():.1%}) | mora oficial (A): {int(d.mora_oficial.sum())}")
    print(f"Hogares con al menos una mora (B): {int(d.groupby('id_service').mora.max().sum())} de {d.id_service.nunique()}")

    met, oof, cols = evaluar(d)
    met.round(3).to_csv(C.MORA_DIR / "metricas_mora.csv")
    # Entrenar y guardar el modelo final seleccionado
    modelo_final = ajustar_final(d, cols, modelo)

    artefacto = {
        "modelo": modelo_final,
        "variables": cols,
        "nombre_modelo": modelo
    }

    ruta_modelo = C.MODELS_DIR / f"mora_{modelo}.pkl"

    with open(ruta_modelo, "wb") as f:
        pickle.dump(artefacto, f)

    print(f"Modelo guardado en: {ruta_modelo}")
    print("\nMétricas fuera de muestra (GroupKFold por hogar):")
    print(met[["auc", "pr_auc", "brier", "auc_vs_oficial", "prevalencia"]].round(3).to_string())
    fig_curvas(d, {k: v for k, v in oof.items() if k != "bosque+hogar"})
    reglas = interpretar(d, cols, modelo)
    print("\nReglas del árbol (profundidad 3):\n" + reglas)

    # p_mora por hogar: media de las probabilidades fuera de muestra de sus últimas facturas
    d["p_oof"] = oof[modelo]
    d.to_csv(C.MORA_DIR / "oof_facturas.csv", index=False)
    ult = d.groupby("id_service").tail(C.MORA_ULTIMAS)
    ph = ult.groupby("id_service").p_oof.mean().rename("p_mora")
    extra = d.groupby("id_service").agg(mora_hist=("mora", "mean"), p_mora_media=("p_oof", "mean"))
    out = pd.concat([ph, extra], axis=1).reset_index()
    out["nivel_riesgo"] = pd.cut(out.p_mora, [-1, 0.15, C.P_MORA_ALTO, 2],
                                 labels=["bajo", "medio", "alto"])
    out.to_csv(C.OUT_DIR / "mora_hogares.csv", index=False)
    print(f"\nModelo que alimenta el ICE: {modelo}")
    print(out.sort_values("p_mora", ascending=False).round(3).to_string(index=False))
    return out, met
