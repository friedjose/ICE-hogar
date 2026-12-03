"""Perfiles de consumo con K-Means: elección de K, ajuste, nombres y gráficas."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config as C


def preparar_matriz(hogares, cols=None):
    cols = cols or C.VARS_CLUSTER
    X = hogares.set_index("id_service")[cols].astype(float)
    X = X.fillna(X.median())
    Z = pd.DataFrame(StandardScaler().fit_transform(X), index=X.index, columns=cols)
    return X, Z


def evaluar_k(Z):
    lo, hi = C.K_RANGO
    filas, ref = [], {}
    for k in range(lo, min(hi, len(Z) - 1) + 1):
        km = KMeans(k, n_init=50, random_state=C.RANDOM_STATE).fit(Z)
        ref[k] = km.labels_
        aris = [adjusted_rand_score(km.labels_,
                                    KMeans(k, n_init=10, random_state=s).fit_predict(Z))
                for s in range(C.K_SEMILLAS)]
        filas.append(dict(k=k, silhouette=silhouette_score(Z, km.labels_),
                          davies_bouldin=davies_bouldin_score(Z, km.labels_),
                          inercia=km.inertia_, estabilidad_ari=np.mean(aris),
                          tam_min=int(np.bincount(km.labels_).min())))
    return pd.DataFrame(filas).set_index("k")


def sugerir_k(ev):
    """Mejor silhouette entre K=3..5 exigiendo grupos de al menos 2 hogares."""
    cand = ev[(ev.index >= 3) & (ev.index <= 5) & (ev.tam_min >= 2)]
    return int((cand if len(cand) else ev).silhouette.idxmax())


def ajustar(Z, k):
    km = KMeans(k, n_init=100, random_state=C.RANDOM_STATE).fit(Z)
    return km.labels_, km


def nombrar(X, labels):
    """Nombra cada grupo por lo que más lo distingue (z-score del promedio vs todos los hogares)."""
    mu, sd = X.mean(), X.std().replace(0, 1)
    medias = X.groupby(labels).mean()
    z = (medias - mu) / sd
    rel = (medias / mu.replace(0, np.nan) - 1).abs()   # diferencia relativa vs el promedio
    reglas = [("pct_punta", "Pico nocturno"), ("pct_dia", "Diurno"), ("pct_manana", "Matutino"),
              ("pct_madrugada", "Madrugador"), ("base_ratio", "Base alta"),
              ("kwh_dia_log", "Alto consumo"), ("cv_diario", "Irregular"),
              ("ratio_finde", "Fin de semana")]
    nombres = {}
    for g, fila in z.iterrows():
        # una etiqueta exige diferencia estadística (z > 0.5) Y material (> 10 % sobre el promedio)
        tags = [(fila[v], n) for v, n in reglas
                if v in fila and fila[v] > 0.5 and rel.loc[g, v] > 0.10]
        tags = [n for _, n in sorted(tags, reverse=True)[:2]]
        bajo = ("Bajo consumo" if fila.get("kwh_dia_log", 0) < -0.5
                and rel.loc[g, "kwh_dia_log"] > 0.05 else None)
        nombres[g] = " + ".join(tags) if tags else (bajo or "Sin rasgo distintivo")
    # evitar nombres repetidos
    vistos = {}
    for g, n in list(nombres.items()):
        vistos[n] = vistos.get(n, 0) + 1
        if vistos[n] > 1:
            nombres[g] = f"{n} ({vistos[n]})"
    return nombres, z


# ------------------------------------------------------------- gráficas
def fig_evaluacion(ev, k):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    ev.silhouette.plot(ax=axs[0], marker="o", title="Silhouette (más alto = mejor)")
    ev.inercia.plot(ax=axs[1], marker="o", title="Inercia (codo)")
    ev.estabilidad_ari.plot(ax=axs[2], marker="o", title="Estabilidad entre semillas (ARI)")
    for a in axs:
        a.axvline(k, color="red", ls="--", alpha=.5); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(C.PERFILES_DIR / "01_eleccion_k.png", dpi=130); plt.close(fig)


def fig_pca(Z, labels, nombres):
    pca = PCA(2, random_state=C.RANDOM_STATE)
    P = pca.fit_transform(Z)
    fig, ax = plt.subplots(figsize=(8, 6))
    for g in sorted(set(labels)):
        m = labels == g
        ax.scatter(P[m, 0], P[m, 1], s=90, label=f"{g}: {nombres[g]}")
    for (x, y), h in zip(P, Z.index):
        ax.annotate(h, (x, y), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.0%})",
           ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.0%})", title="Hogares y segmentos (PCA)")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(C.PERFILES_DIR / "02_pca_segmentos.png", dpi=130); plt.close(fig)
    return P


def fig_curvas(hogares, labels, nombres):
    h = hogares.set_index("id_service")
    cols = [f"perfil_h{x:02d}" for x in range(24)]
    kwh_h = h[cols].mul(h["kwh_dia_prom"], axis=0)   # kWh en cada hora de un día típico
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axvspan(min(C.PUNTA_H) - .5, max(C.PUNTA_H) + .5, color="orange", alpha=.12)
    for g in sorted(set(labels)):
        ax.plot(range(24), kwh_h[labels == g].mean().values, marker="o", ms=3,
                label=f"{nombres[g]} (n={int((labels == g).sum())})")
    ax.set_xticks(range(0, 24, 2))
    ax.set(xlabel="Hora", ylabel="kWh por hora (día típico)", title="Curva promedio por segmento")
    ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(C.PERFILES_DIR / "03_curvas_segmentos.png", dpi=130); plt.close(fig)


def fig_zscores(z, nombres):
    z = z.rename(index=nombres)
    fig, ax = plt.subplots(figsize=(9, 0.9 * len(z) + 1.5))
    im = ax.imshow(z.values, cmap="coolwarm", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(z.shape[1])); ax.set_xticklabels(z.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(z))); ax.set_yticklabels(z.index)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            ax.text(j, i, f"{z.values[i, j]:.1f}", ha="center", va="center", fontsize=8)
    ax.set_title("Qué distingue a cada segmento (z-score vs el promedio de los 22 hogares)")
    fig.colorbar(im)
    fig.tight_layout(); fig.savefig(C.PERFILES_DIR / "04_distintivos_segmentos.png", dpi=130); plt.close(fig)


# ------------------------------------------------------------ orquestador
def correr_perfiles(hogares, k=None):
    C.crear_carpetas()
    X, Z = preparar_matriz(hogares)
    ev = evaluar_k(Z)
    k_sug = sugerir_k(ev)
    k = k or k_sug
    labels, km = ajustar(Z, k)
    nombres, z = nombrar(X, labels)

    seg = pd.DataFrame({"id_service": X.index, "cluster": labels})
    seg["segmento"] = seg.cluster.map(nombres)
    seg.to_csv(C.OUT_DIR / "segmentos.csv", index=False)
    ev.to_csv(C.PERFILES_DIR / "evaluacion_k.csv")

    resumen = hogares.set_index("id_service").loc[X.index].groupby(labels)[
        [c for c in C.VARS_CLUSTER if c != "kwh_dia_log"] + ["kwh_dia_prom", "carga_base_p5",
                                                              "factor_potencia", "pct_tardias"]
    ].mean()
    resumen.insert(0, "n_hogares", np.bincount(labels))
    resumen.index = [nombres[g] for g in resumen.index]
    resumen.to_csv(C.PERFILES_DIR / "resumen_segmentos.csv")

    fig_evaluacion(ev, k)
    fig_pca(Z, labels, nombres)
    fig_curvas(hogares, labels, nombres)
    fig_zscores(z, nombres)

    print("\n=== PERFILES (K-Means) ===")
    print(ev.round(3).to_string())
    print(f"\nK sugerido: {k_sug} | K usado: {k}")
    print(resumen.round(3).T.to_string())
    print("\nSegmentos por hogar:\n", seg.sort_values("cluster").to_string(index=False))
    return seg, ev
