"""Índice de Comportamiento Energético (ICE): subíndices, pesos, puntaje y sensibilidad."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

NOMBRES = {"base": "Eficiencia base", "punta": "Gestión de punta", "regularidad": "Regularidad",
           "tecnica": "Calidad técnica", "pago": "Salud de pago"}


# -------------------------------------------------------------- subíndices
def _mm(s, mayor_mejor=True, lo=5, hi=95):
    """Escala 0-100 con winsorización en p5-p95 (robusta a atípicos)."""
    a, b = s.quantile(lo / 100), s.quantile(hi / 100)
    if not np.isfinite(a) or b == a:
        return pd.Series(np.where(s.notna(), 50.0, np.nan), index=s.index)
    x = (s.clip(a, b) - a) / (b - a) * 100
    return x if mayor_mejor else 100 - x


def _combinar(partes):
    """Promedio ponderado ignorando componentes sin dato."""
    num = sum(s.fillna(0) * w for s, w in partes)
    den = sum(s.notna().astype(float) * w for s, w in partes)
    return (num / den.replace(0, np.nan)).fillna(50.0)


def subindices(h, p_mora):
    h = h.set_index("id_service").copy()
    h["kwh_punta_dia"] = h.pct_punta * h.kwh_dia_prom
    S = pd.DataFrame(index=h.index)
    S["base"] = _combinar([(_mm(h.carga_base_p5, False), .6), (_mm(h.base_noche, False), .4)])
    S["punta"] = _combinar([(_mm(h.pct_punta, False), .5), (_mm(h.kwh_punta_dia, False), .5)])
    S["regularidad"] = _combinar([(_mm(h.cv_diario, False), .6), (_mm(h.salto_rel, False), .4)])
    S["tecnica"] = _combinar([(_mm(h.factor_potencia, True), .4), (_mm(h.desbalance_i, False), .3),
                              (_mm(h.reactiva_exceso_pct, False), .3)])
    S["pago"] = 100 * (1 - p_mora.reindex(h.index).fillna(p_mora.median()))
    return S[C.SUBINDICES]


# ------------------------------------------------------------------ pesos
def pesos_negocio():
    w = pd.Series(C.PESOS_NEGOCIO)[C.SUBINDICES]
    return w / w.sum()


def pesos_ahp():
    n = len(C.SUBINDICES)
    idx = {k: i for i, k in enumerate(C.SUBINDICES)}
    A = np.ones((n, n))
    for (a, b), v in C.AHP_PARES.items():
        A[idx[a], idx[b]], A[idx[b], idx[a]] = v, 1 / v
    vals, vecs = np.linalg.eig(A)
    k = np.argmax(vals.real)
    w = np.abs(vecs[:, k].real); w = w / w.sum()
    ri = {3: .58, 4: .90, 5: 1.12, 6: 1.24}.get(n, 1.12)
    cr = ((vals.real[k] - n) / (n - 1)) / ri
    return pd.Series(w, index=C.SUBINDICES), cr


def pesos_entropia(S):
    P = S.clip(lower=1e-9)
    P = P / P.sum()
    e = -(P * np.log(P)).sum() / np.log(len(S))
    d = 1 - e
    return d / d.sum()


def calcular_pesos(S):
    ahp, cr = pesos_ahp()
    ent = pesos_entropia(S)
    hib = (ahp + ent) / 2
    W = pd.DataFrame({"negocio": pesos_negocio(), "ahp": ahp, "entropia": ent, "hibrido": hib / hib.sum()})
    return W, cr


# ------------------------------------------------------------ sensibilidad
def sensibilidad(S, w):
    rng = np.random.default_rng(C.RANDOM_STATE)
    base = S @ w
    r0 = base.rank(ascending=False)
    niv0 = _nivel(base)
    ranks, rhos, mismo = [], [], []
    for _ in range(C.SENS_SIMULACIONES):
        wp = w * rng.uniform(1 - C.SENS_VARIACION, 1 + C.SENS_VARIACION, len(w))
        wp = wp / wp.sum()
        ice = S @ wp
        r = ice.rank(ascending=False)
        ranks.append(r.values)
        rhos.append(np.corrcoef(r0, r)[0, 1])
        mismo.append((_nivel(ice) == niv0).values)
    ranks = np.array(ranks)
    out = pd.DataFrame({
        "ranking_base": r0.astype(int),
        "ranking_p5": np.percentile(ranks, 5, axis=0),
        "ranking_p95": np.percentile(ranks, 95, axis=0),
        "pct_mismo_nivel": np.mean(mismo, axis=0) * 100}, index=S.index)
    return out, float(np.mean(rhos)), float(np.min(rhos))


def _nivel(ice):
    r = ice.rank(method="first")
    return pd.cut(r, [0, len(ice) / 3, 2 * len(ice) / 3, len(ice)], labels=["Bajo", "Medio", "Alto"])


# ---------------------------------------------------------------- gráficas
def fig_ice(S, w, ice):
    orden = ice.sort_values().index
    contrib = S.mul(w, axis=1).loc[orden]
    fig, ax = plt.subplots(figsize=(9, 7))
    izq = np.zeros(len(contrib))
    for c in C.SUBINDICES:
        ax.barh(contrib.index, contrib[c], left=izq, label=f"{NOMBRES[c]} ({w[c]:.0%})")
        izq += contrib[c].values
    ax.set(xlabel="Puntos de ICE", title=f"ICE por hogar y contribución de cada subíndice (pesos: {C.ICE_METODO})")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(C.ICE_DIR / "01_ice_por_hogar.png", dpi=130); plt.close(fig)


def fig_pesos(W):
    ax = W.plot.bar(figsize=(8, 4), rot=0)
    ax.set(title="Pesos por método", ylabel="peso")
    ax.set_xticklabels([NOMBRES[c] for c in W.index], rotation=20)
    ax.figure.tight_layout(); ax.figure.savefig(C.ICE_DIR / "02_pesos_metodos.png", dpi=130)
    plt.close(ax.figure)


# ------------------------------------------------------------ orquestador
def correr_ice(hogares, mora_h, segmentos, metodo=None):
    C.crear_carpetas()
    metodo = metodo or C.ICE_METODO
    S = subindices(hogares, mora_h.set_index("id_service").p_mora)
    W, cr = calcular_pesos(S)
    w = W[metodo]
    ice = (S @ w).rename("ICE")

    # ICE con cada método, para mostrar que el ranking es estable entre enfoques
    comp = pd.DataFrame({m: S @ W[m] for m in W.columns})
    corr_met = comp.rank().corr()
    sens, rho_medio, rho_min = sensibilidad(S, w)

    tabla = S.round(1).copy()
    tabla.insert(0, "ICE", ice.round(1))
    tabla.insert(1, "nivel_ice", _nivel(ice))
    tabla = tabla.join(segmentos.set_index("id_service")[["segmento"]])
    tabla["segmento_energetico"] = tabla.segmento + " | ICE " + tabla.nivel_ice.astype(str)
    tabla = tabla.join(mora_h.set_index("id_service")[["p_mora"]].round(3))
    tabla = tabla.reset_index().sort_values("ICE", ascending=False)
    tabla.to_csv(C.OUT_DIR / "ice_tabla.csv", index=False)
    W.round(4).to_csv(C.ICE_DIR / "pesos.csv")
    sens.round(2).to_csv(C.ICE_DIR / "sensibilidad.csv")
    comp.round(1).to_csv(C.ICE_DIR / "ice_por_metodo.csv")
    fig_ice(S, w, ice)
    fig_pesos(W)

    print("\n=== ICE ===")
    print(f"Método de pesos: {metodo}")
    print(W.round(3).to_string())
    print(f"Consistencia del AHP (CR, debe ser < 0.10): {cr:.3f}")
    print(f"\nSensibilidad ±{C.SENS_VARIACION:.0%} en pesos ({C.SENS_SIMULACIONES} simulaciones): "
          f"correlación de ranking media {rho_medio:.3f}, mínima {rho_min:.3f}")
    print("Correlación de ranking entre métodos:\n", corr_met.round(3).to_string())
    print("\nTabla ICE:\n", tabla.to_string(index=False))
    return tabla, W, sens
