"""Variables por hogar: consumo (carga base, punta, perfil 24 h, técnicas) y pago."""
import numpy as np
import pandas as pd

from . import config as C


def _feats_hogar(g):
    d = {}
    c = g.cons
    s = g.set_index("date").cons.asfreq("h")
    tot = c.sum()
    diario = g.groupby("dia").cons.sum()
    meses = g.groupby("mes").cons.sum()
    meses = meses.iloc[1:-1] if len(meses) > 2 else meses  # sin meses incompletos de borde

    d["horas"] = int(c.notna().sum())
    d["kwh_hora_medio"] = c.mean()
    d["kwh_dia_prom"] = diario.mean()
    d["kwh_dia_log"] = np.log1p(diario.mean())
    d["kwh_mes_prom"] = diario.mean() * 30

    # Consumo permanente (carga base)
    d["carga_base_p5"] = c.quantile(0.05)
    d["base_noche"] = g.loc[g.hora.isin([2, 3, 4]), "cons"].mean()
    d["base_ratio"] = d["carga_base_p5"] / d["kwh_hora_medio"] if d["kwh_hora_medio"] else np.nan

    # Perfil 24 h normalizado y bandas
    perf = g.groupby("hora").cons.mean().reindex(range(24))
    share = perf / perf.sum()
    for h in range(24):
        d[f"perfil_h{h:02d}"] = share.iloc[h]
    d["pico_valle"] = perf.max() / max(perf.min(), 1e-6)
    d["hora_pico"] = int(perf.idxmax())
    d["hora_valle"] = int(perf.idxmin())
    for nombre, horas in C.BANDAS.items():
        d[f"pct_{nombre}"] = c[g.hora.isin(horas)].sum() / tot if tot else np.nan

    q99 = c.quantile(0.99)
    d["factor_carga"] = c.mean() / q99 if q99 else np.nan
    d["ratio_finde"] = c[g.finde].mean() / c[~g.finde].mean()
    d["cv_diario"] = diario.std() / diario.mean()
    d["tendencia_pct_mes"] = (np.polyfit(range(len(meses)), meses.values, 1)[0] / meses.mean() * 100
                              if len(meses) >= 4 else np.nan)

    # Saltos bruscos hora a hora (arranque de cargas grandes: ducha, horno, aire)
    dif = s.diff()
    d["salto_p95"] = dif.quantile(0.95)
    d["salto_rel"] = d["salto_p95"] / d["kwh_hora_medio"] if d["kwh_hora_medio"] else np.nan

    # Autogeneración
    d["inj_total"] = g.injec.sum()
    d["autogenera"] = bool(d["inj_total"] > 0)
    d["pct_horas_inyecta"] = (g.injec > 0).mean()
    d["inj_sobre_cons"] = d["inj_total"] / tot if tot else np.nan

    # Reactiva y factor de potencia
    q = g.reactive_in.sum()
    d["factor_potencia"] = tot / np.sqrt(tot ** 2 + q ** 2) if tot else np.nan
    d["reactiva_exceso_pct"] = g.reactive_ex.sum() / tot if tot else np.nan
    d["pct_horas_exceso"] = (g.reactive_ex > 0).mean()

    # Fases y desbalance
    i = g[["ia", "ib", "ic"]]
    d["fases_activas"] = int((i.mean() > 0.2).sum())
    if d["fases_activas"] == 3:
        m = i.mean(axis=1).replace(0, np.nan)
        d["desbalance_i"] = (i.sub(m, axis=0).abs().max(axis=1) / m).median()
    else:
        d["desbalance_i"] = np.nan

    # Voltaje
    v = g[["va", "vb", "vc"]]
    act = v.columns[v.mean() > 50]
    if len(act):
        vm = v[act].mean(axis=1)
        d["v_medio"], d["v_cv"], d["v_p1"] = vm.mean(), vm.std() / vm.mean(), vm.quantile(0.01)
    else:
        d["v_medio"] = d["v_cv"] = d["v_p1"] = np.nan
    return pd.Series(d)


def features_consumo(cons):
    f = pd.DataFrame({h: _feats_hogar(g) for h, g in cons.groupby("id_service")}).T
    f.index.name = "id_service"
    return f.apply(lambda s: pd.to_numeric(s, errors="coerce"))


def features_pago(fact):
    p = fact.groupby("id_service").agg(
        n_facturas=("id_service", "size"),
        valor_medio=("payment_value", "mean"),
        kwh_mes_fact=("kwh_mes", "mean"),
        tarifa_kwh=("tarifa_kwh", "mean"),
        peso_subsidio=("peso_subsidio", "mean"),
        intereses_total=("c_intereses_mora", "sum"),
        reactiva_cobrada=("c_reactiva_exceso", "sum"),
        atraso_medio=("dias_atraso", lambda s: s.clip(lower=0).mean()),
        pct_tardias=("mora", "mean"),
        n_en_mora_corte=("en_mora_corte", "sum"),
        max_dias_mora=("dias_mora_corte", "max"),
        usa_pse=("usa_pse", "mean"),
    )
    p["perfil_tarifario"] = fact.groupby("id_service").perfil_tarifario.agg(
        lambda s: s.mode().iloc[0])
    return p


def construir_hogares(cons, fact, cuentas):
    return (cuentas.set_index("id_service")
            .join(features_consumo(cons))
            .join(features_pago(fact))
            .reset_index())
