"""Portafolio: reglas señal → producto, ahorro en kWh y pesos, y fichas por cliente."""
import numpy as np
import pandas as pd

from . import config as C

NOMBRE = {
    "EFICIENCIA": "Eficiencia energética (diagnóstico profundo)",
    "SOLAR": "Solar",
    "SOLAR_COMUNITARIA": "Solar comunitaria (VPP / respuesta de la demanda)",
    "SOLAR_BATERIAS": "Solar + baterías",
    "EPM_A_TU_PUERTA": "EPM a tu puerta",
    "PREPAGO": "Energía prepago",
}


def base_hogares(hogares, ice_t, mora_h):
    h = (hogares.set_index("id_service")
         .join(ice_t.set_index("id_service")[["ICE", "nivel_ice", "segmento", "segmento_energetico"]])
         .join(mora_h.set_index("id_service")[["p_mora"]]))
    h["tarifa"] = h.tarifa_kwh.fillna(h.tarifa_kwh.median()).fillna(C.TARIFA_DEFECTO)
    h["total_anual"] = h.kwh_dia_prom * 365
    h["base_anual"] = np.minimum(h.carga_base_p5 * 8760, h.total_anual)
    h["dia_anual"] = h.pct_dia * h.total_anual
    h["punta_anual"] = h.pct_punta * h.total_anual
    h["kw_punta"] = h.punta_anual / (365 * len(C.PUNTA_H))     # kW promedio en la punta
    return h


def _candidatos(h):
    P = C.PRODUCTOS
    q = dict(base60=h.carga_base_p5.quantile(.75), punta60=h.pct_punta.quantile(.75),
             dia50=h.pct_dia.median(), kwh50=h.kwh_dia_prom.median(),
             kwh60=h.kwh_dia_prom.quantile(.6), vcv80=h.v_cv.quantile(.8))
    med_base = h.carga_base_p5.median() * 1000
    med_punta = h.pct_punta.median()
    ok = lambda v: pd.notna(v)
    filas = []
    for hid, r in h.iterrows():
        pm = r.p_mora
        # ---- EFICIENCIA
        p = P["EFICIENCIA"]
        sen = []
        if r.carga_base_p5 >= q["base60"]:
            sen.append(f"consumo permanente de {r.carga_base_p5 * 1000:.0f} W (mediana de los hogares: {med_base:.0f} W)")
        if ok(r.factor_potencia) and r.factor_potencia < 0.85:
            sen.append(f"factor de potencia bajo ({r.factor_potencia:.2f})")
        if ok(r.reactiva_cobrada) and r.reactiva_cobrada > h.reactiva_cobrada.quantile(.75):
            sen.append(f"se le cobró energía reactiva en exceso (${r.reactiva_cobrada:,.0f})")
        if ok(r.desbalance_i) and r.desbalance_i >= 0.25:
            sen.append(f"corrientes desbalanceadas entre fases ({r.desbalance_i:.0%})")
        filas.append(dict(
            id_service=hid, producto="EFICIENCIA", elegible=bool(sen), adopcion=p["adopcion"],
            kwh=p["red_base"] * r.base_anual + p["red_resto"] * (r.total_anual - r.base_anual),
            kw_evitado=p["red_base"] * r.carga_base_p5 + p["red_resto"] * max(r.kw_punta - r.carga_base_p5, 0),
            extra_cop=0.0, senal="; ".join(sen)))
        # ---- SOLAR
        p = P["SOLAR"]
        el = (not r.autogenera) and r.pct_dia >= q["dia50"] and r.kwh_dia_prom >= q["kwh50"] and pm < C.P_MORA_ALTO
        filas.append(dict(
            id_service=hid, producto="SOLAR", elegible=bool(el), adopcion=p["adopcion"],
            kwh=p["cobertura_dia"] * r.dia_anual, kw_evitado=0.0, extra_cop=0.0,
            senal=f"{r.pct_dia:.0%} de su consumo ocurre entre 10 a. m. y 6 p. m. ({r.kwh_dia_prom:.1f} kWh/día), "
                  f"sin generación propia y con riesgo de pago bajo ({pm:.0%})"))
        # ---- SOLAR + BATERÍAS
        p = P["SOLAR_BATERIAS"]
        el = bool(r.autogenera) or (r.pct_punta >= q["punta60"] and r.pct_dia >= q["dia50"]
                                    and r.kwh_dia_prom >= q["kwh60"] and pm < C.P_MORA_ALTO)
        sen = (f"ya inyecta {r.inj_sobre_cons:.0%} de lo que consume: almacenar sus excedentes para la punta"
               if r.autogenera else
               f"consumo diurno alto ({r.pct_dia:.0%}) y {r.pct_punta:.0%} en punta de 6 a 10 p. m.: "
               f"la batería traslada la generación solar a esas horas")
        filas.append(dict(
            id_service=hid, producto="SOLAR_BATERIAS", elegible=el, adopcion=p["adopcion"],
            kwh=p["cobertura"] * (r.dia_anual + r.punta_anual), kw_evitado=p["red_punta"] * r.kw_punta,
            extra_cop=0.0, senal=sen))
        # ---- SOLAR COMUNITARIA
        p = P["SOLAR_COMUNITARIA"]
        el = (not r.autogenera) and (pm >= C.P_MORA_ALTO or r.pct_punta >= q["punta60"])
        motivo = (f"riesgo de pago alto ({pm:.0%}): ahorra sin inversión inicial" if pm >= C.P_MORA_ALTO
                  else f"{r.pct_punta:.0%} de su consumo cae en punta (mediana {med_punta:.0%}): "
                       f"puede participar en respuesta de la demanda sin instalar nada")
        filas.append(dict(
            id_service=hid, producto="SOLAR_COMUNITARIA", elegible=bool(el), adopcion=p["adopcion"],
            kwh=p["ahorro_total"] * r.total_anual, kw_evitado=p["red_punta"] * r.kw_punta,
            extra_cop=0.0, senal=motivo))
        # ---- EPM A TU PUERTA
        p = P["EPM_A_TU_PUERTA"]
        sen = []
        if ok(r.desbalance_i) and r.desbalance_i >= 0.25:
            sen.append(f"desbalance de corriente entre fases ({r.desbalance_i:.0%}): revisar la red interna")
        if ok(r.v_cv) and r.v_cv >= q["vcv80"]:
            sen.append(f"voltaje inestable (variación {r.v_cv:.1%})")
        if ok(r.v_p1) and ok(r.v_medio) and r.v_p1 < 0.93 * r.v_medio:
            sen.append("caídas de voltaje frecuentes")
        filas.append(dict(
            id_service=hid, producto="EPM_A_TU_PUERTA", elegible=bool(sen), adopcion=p["adopcion"],
            kwh=p["ahorro_total"] * r.total_anual, kw_evitado=p["red_punta"] * r.kw_punta,
            extra_cop=0.0, senal="; ".join(sen)))
        # ---- PREPAGO
        p = P["PREPAGO"]
        interes_anual = r.intereses_total * 12 / max(r.n_facturas, 1)
        el = pm >= C.P_MORA_ALTO or r.n_en_mora_corte >= 2 or r.pct_tardias >= 0.40 or r.intereses_total > 0
        filas.append(dict(
            id_service=hid, producto="PREPAGO", elegible=bool(el), adopcion=p["adopcion"],
            kwh=p["ahorro_total"] * r.total_anual, kw_evitado=p["red_punta"] * r.kw_punta,
            extra_cop=interes_anual,
            senal=f"{r.pct_tardias:.0%} de sus facturas se pagaron tarde y su prob. de mora es {pm:.0%}; "
                  f"pagó ${r.intereses_total:,.0f} en intereses de mora"))
    c = pd.DataFrame(filas)
    c["ahorro_cop"] = c.kwh * c.id_service.map(h.tarifa) + c.extra_cop
    return c


def seleccionar(cand, h):
    el = cand[cand.elegible].copy()
    maxkw = max(cand.kw_evitado.max(), 1e-9)
    el["prioridad"] = el.ahorro_cop * el.adopcion * (1 + el.kw_evitado / maxkw)
    top = (el.sort_values(["id_service", "prioridad"], ascending=[True, False])
             .groupby("id_service").head(3))
    # hogares sin ninguna señal crítica: diagnóstico preventivo
    faltan = sorted(set(h.index) - set(top.id_service))
    if faltan:
        f = cand[(cand.id_service.isin(faltan)) & (cand.producto == "EFICIENCIA")].copy()
        f["senal"] = "sin señales críticas: diagnóstico preventivo de eficiencia"
        f["prioridad"] = f.ahorro_cop * f.adopcion
        top = pd.concat([top, f])
    top = top.sort_values(["id_service", "prioridad"], ascending=[True, False]).reset_index(drop=True)
    top["rank"] = top.groupby("id_service").cumcount() + 1
    # tope: el ahorro combinado no puede superar un % del consumo (evita doble conteo)
    tot = top.groupby("id_service").kwh.transform("sum")
    lim = top.id_service.map(h.total_anual) * C.TOPE_AHORRO_TOTAL
    f = np.minimum(1.0, lim / tot.replace(0, np.nan)).fillna(1.0)
    for c in ("kwh", "kw_evitado", "ahorro_cop"):
        top[c] = top[c] * f
    return top


def escribir_fichas(h, top):
    C.crear_carpetas()
    todas = []
    for hid, r in h.iterrows():
        t = top[top.id_service == hid]
        L = [f"# Ficha del hogar {hid}", "",
             f"**ICE: {r.ICE:.1f}** (nivel {r.nivel_ice}) · **Segmento:** {r.segmento} · "
             f"**Prob. de mora:** {r.p_mora:.0%}", "",
             "## Cómo y cuándo consume",
             f"- Consumo promedio: {r.kwh_dia_prom:.1f} kWh/día (≈ {r.kwh_mes_prom:.0f} kWh/mes)",
             f"- Consumo permanente (carga base): {r.carga_base_p5 * 1000:.0f} W",
             f"- Hora pico: {int(r.hora_pico)}:00 · hora valle: {int(r.hora_valle)}:00",
             f"- Consumo en punta (6-10 p. m.): {r.pct_punta:.0%} del total · diurno: {r.pct_dia:.0%} · "
             f"madrugada: {r.pct_madrugada:.0%}",
             f"- Factura promedio: ${r.valor_medio:,.0f}", "",
             "## Oportunidades de mejora (priorizadas)"]
        for _, x in t.iterrows():
            L += [f"{int(x['rank'])}. **{NOMBRE[x.producto]}** (`{x.producto}`)",
                  f"   - Señal en los datos: {x.senal}",
                  f"   - Ahorro estimado: {x.kwh:,.0f} kWh/año · ${x.ahorro_cop:,.0f} COP/año · "
                  f"{x.kw_evitado * 1000:,.0f} W menos en punta"]
        L += ["", f"**Total si adopta el portafolio:** {t.kwh.sum():,.0f} kWh/año "
                  f"({t.kwh.sum() / r.total_anual:.0%} de su consumo) · ${t.ahorro_cop.sum():,.0f} COP/año",
              "", "_Supuestos de ahorro y adopción en `ice/config.py`._"]
        (C.FICHAS_DIR / f"{hid}.md").write_text("\n".join(L), encoding="utf-8")
        todas.append("\n".join(L))
    (C.FICHAS_DIR / "fichas_todas.md").write_text("\n\n---\n\n".join(todas), encoding="utf-8")


def correr_portafolio(hogares, ice_t, mora_h):
    C.crear_carpetas()
    h = base_hogares(hogares, ice_t, mora_h)
    cand = _candidatos(h)
    top = seleccionar(cand, h)
    top.to_csv(C.PORTAFOLIO_DIR / "portafolio_largo.csv", index=False)

    ancho = h[["ICE", "segmento"]].copy()
    for k in (1, 2, 3):
        t = top[top["rank"] == k].set_index("id_service")
        ancho[f"producto_{k}"] = t.producto
    s = top.groupby("id_service").agg(ahorro_kwh_anual=("kwh", "sum"), ahorro_cop_anual=("ahorro_cop", "sum"),
                                      kw_punta_evitado=("kw_evitado", "sum"))
    ancho = ancho.join(s)
    ancho["ahorro_pct_consumo"] = ancho.ahorro_kwh_anual / h.total_anual
    ancho = ancho.reset_index().round(3)
    ancho.to_csv(C.OUT_DIR / "portafolio_hogares.csv", index=False)
    escribir_fichas(h, top)

    print("\n=== PORTAFOLIO ===")
    print("Elegibilidad por producto (hogares que cumplen la regla):")
    print(cand.groupby("producto").elegible.sum().to_string())
    print("\nPortafolio por hogar:\n", ancho.to_string(index=False))
    print(f"\nFichas en {C.FICHAS_DIR}")
    return top, h
