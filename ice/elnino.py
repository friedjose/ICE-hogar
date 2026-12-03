"""Estrategia ante El Niño: MW evitados en punta, GWh ahorrados y clientes en riesgo por alza."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C


def _riesgo(h, ahorro_kwh, alza):
    """Riesgo de mora tras un alza de tarifa, sin plan y con plan (supuestos en config)."""
    share = (h.tarifa_kwh * h.kwh_mes_fact / h.valor_medio).clip(0, 1).fillna(0.8)  # peso de la energía en la factura
    r = (ahorro_kwh / h.total_anual).clip(0, 1)
    inc_sin = alza * share
    inc_con = (1 + alza * share) * (1 - r * share) - 1
    p0 = h.p_mora
    p_sin = np.minimum(1, p0 * (1 + C.SENS_MORA * inc_sin.clip(lower=0)))
    p_con = np.minimum(1, p0 * (1 + C.SENS_MORA * inc_con.clip(lower=0)))
    compensada = ((inc_sin - inc_con) / inc_sin.replace(0, np.nan)).clip(0, 1).fillna(0)
    return pd.DataFrame(dict(
        factura_actual=h.valor_medio, factura_sin_plan=h.valor_medio * (1 + inc_sin),
        factura_con_plan=h.valor_medio * (1 + inc_con), alza_compensada=compensada,
        extra_mensual_sin_plan=h.valor_medio * inc_sin, extra_mensual_con_plan=h.valor_medio * inc_con,
        p_mora_hoy=p0, p_mora_sin_plan=p_sin, p_mora_con_plan=p_con,
        riesgo_hoy=p0 >= C.UMBRAL_RIESGO, riesgo_sin_plan=p_sin >= C.UMBRAL_RIESGO,
        riesgo_con_plan=p_con >= C.UMBRAL_RIESGO))


def correr_elnino(h, top):
    C.crear_carpetas()
    n = len(h)
    esc = C.N_CLIENTES_EPM / n
    ahorro, riesgo, plan = [], [], None
    for nombre, fac in C.ESCENARIOS.items():
        t = top.copy()
        t["adop"] = np.minimum(1, t.adopcion * fac)
        for c, o in (("kwh", "kwh_e"), ("kw_evitado", "kw_e"), ("ahorro_cop", "cop_e")):
            t[o] = t[c] * t.adop
        por_h = t.groupby("id_service")[["kwh_e", "kw_e", "cop_e"]].sum().reindex(h.index).fillna(0)
        mw = por_h.kw_e.sum() / 1000 * C.FACTOR_COINCIDENCIA
        ahorro.append(dict(
            escenario=nombre, mult_adopcion=fac, mw_punta_muestra=mw, gwh_muestra=por_h.kwh_e.sum() / 1e6,
            cop_millones_muestra=por_h.cop_e.sum() / 1e6, mw_punta_epm=mw * esc,
            gwh_epm=por_h.kwh_e.sum() / 1e6 * esc, cop_millones_epm=por_h.cop_e.sum() / 1e6 * esc,
            ahorro_pct_consumo=por_h.kwh_e.sum() / h.total_anual.sum()))
        for an, a in C.ALZAS.items():
            R = _riesgo(h, por_h.kwh_e, a)
            nuevos = R.riesgo_sin_plan & ~R.riesgo_hoy
            riesgo.append(dict(
                escenario=nombre, alza=an, alza_pct=a, en_riesgo_hoy=int(R.riesgo_hoy.sum()),
                en_riesgo_por_alza=int(R.riesgo_sin_plan.sum()), nuevos_por_alza=int(nuevos.sum()),
                en_riesgo_con_plan=int(R.riesgo_con_plan.sum()),
                rescatados=int((R.riesgo_sin_plan & ~R.riesgo_con_plan).sum()),
                alza_compensada_pct=R.alza_compensada.mean(),
                extra_mensual_sin_plan=R.extra_mensual_sin_plan.mean(),
                extra_mensual_con_plan=R.extra_mensual_con_plan.mean(),
                pct_riesgo_sin_plan=R.riesgo_sin_plan.mean(), pct_riesgo_con_plan=R.riesgo_con_plan.mean(),
                clientes_riesgo_epm_sin_plan=R.riesgo_sin_plan.mean() * C.N_CLIENTES_EPM,
                clientes_riesgo_epm_con_plan=R.riesgo_con_plan.mean() * C.N_CLIENTES_EPM))
            if nombre == "base" and an == "severa":
                plan = R.join(por_h.rename(columns={"kwh_e": "ahorro_kwh_esperado", "kw_e": "kw_punta_evitado_esp",
                                                     "cop_e": "ahorro_cop_esperado"}))
                plan.insert(0, "ICE", h.ICE)
                plan.insert(1, "productos", top.groupby("id_service").producto.agg(" + ".join))
    A, R_ = pd.DataFrame(ahorro), pd.DataFrame(riesgo)
    A.round(4).to_csv(C.NINO_DIR / "elnino_ahorro.csv", index=False)
    R_.round(4).to_csv(C.NINO_DIR / "elnino_riesgo.csv", index=False)
    plan.reset_index().round(3).to_csv(C.OUT_DIR / "plan_elnino_hogares.csv", index=False)

    # figuras
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    A.set_index("escenario").mw_punta_epm.plot.bar(ax=axs[0], rot=0, title="MW evitados en punta (extrapolado)")
    A.set_index("escenario").gwh_epm.plot.bar(ax=axs[1], rot=0, title="GWh ahorrados al año (extrapolado)")
    sev = R_[R_.alza == "severa"].set_index("escenario")
    sev[["clientes_riesgo_epm_sin_plan", "clientes_riesgo_epm_con_plan"]].plot.bar(
        ax=axs[2], rot=0, title=f"Clientes en riesgo (alza {C.ALZAS['severa']:.0%})")
    fig.tight_layout(); fig.savefig(C.NINO_DIR / "01_aporte_elnino.png", dpi=130); plt.close(fig)

    b = A[A.escenario == "base"].iloc[0]
    rs = R_[(R_.escenario == "base") & (R_.alza == "severa")].iloc[0]
    resumen = f"""# Cifras para el pitch (escenario base)

- Muestra: {n} hogares; extrapolación a {C.N_CLIENTES_EPM:,} clientes (SUPUESTO: reemplazar por la cifra oficial).
- **MW evitados en punta:** {b.mw_punta_muestra:.4f} MW en la muestra → **{b.mw_punta_epm:,.1f} MW** extrapolados
  (factor de coincidencia {C.FACTOR_COINCIDENCIA}).
- **GWh ahorrados al año:** {b.gwh_muestra:.4f} GWh en la muestra → **{b.gwh_epm:,.1f} GWh**
  ({b.ahorro_pct_consumo:.1%} del consumo).
- **Ahorro para los clientes:** ≈ ${b.cop_millones_epm:,.0f} millones COP al año.
- **Clientes en riesgo por alza de {rs.alza_pct:.0%}:** {rs.en_riesgo_por_alza} de {n} hogares ({rs.pct_riesgo_sin_plan:.0%})
  sin plan → {rs.en_riesgo_con_plan} ({rs.pct_riesgo_con_plan:.0%}) con plan;
  {rs.rescatados} hogares rescatados. Extrapolado: {rs.clientes_riesgo_epm_sin_plan:,.0f} → {rs.clientes_riesgo_epm_con_plan:,.0f} clientes.
- **Efecto en la factura (alza {rs.alza_pct:.0%}):** el hogar promedio paga ${rs.extra_mensual_sin_plan:,.0f} más al mes sin plan
  y ${rs.extra_mensual_con_plan:,.0f} con plan; el portafolio compensa en promedio el {rs.alza_compensada_pct:.0%} del alza.
- Nota: el riesgo es conservador (el plan evita el incremento de la factura pero no baja el riesgo que el hogar ya tiene hoy);
  el umbral de riesgo ({C.UMBRAL_RIESGO:.0%}) y la sensibilidad ({C.SENS_MORA}) son supuestos en `config.py`.
- Rango entre escenarios: {A.mw_punta_epm.min():,.1f}-{A.mw_punta_epm.max():,.1f} MW y {A.gwh_epm.min():,.1f}-{A.gwh_epm.max():,.1f} GWh.
"""
    (C.OUT_DIR / "resumen_pitch.md").write_text(resumen, encoding="utf-8")

    print("\n=== EL NIÑO ===")
    print(A.round(4).to_string(index=False))
    print("\nRiesgo por alza tarifaria:\n", R_.round(3).to_string(index=False))
    print("\n" + resumen)
    return A, R_, plan
