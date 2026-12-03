# ICE Hogar — Inteligencia energética para cada hogar

**Hackatón Innóvate Grupo EPM 2026**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-00599C)
![AHP](https://img.shields.io/badge/AHP-Multicriteria%20Analysis-23836A)

## Equipo

| Integrante | Rol |
|---|---|
| Ada Imara Mattos Moreno | |
| Jose Fernando Villegas Lora | |

## Descripción

ICE Hogar es una solución de ciencia de datos orientada a comprender el comportamiento energético de los hogares, identificar oportunidades de eficiencia y contribuir a la gestión de la demanda eléctrica ante el fenómeno de El Niño.

Mediante técnicas de aprendizaje automático, análisis multicriterio y simulación de escenarios, se construye un Índice de Comportamiento Energético (ICE) entre 0 y 100, acompañado de un portafolio personalizado de recomendaciones.

La solución transforma los datos de consumo y facturación en decisiones explicables, cuantificables y reproducibles.

## Resultados principales

| Indicador | Resultado |
|---|---:|
| Hogares analizados | 22 |
| Perfiles de consumo identificados | 3 |
| Facturas evaluadas en el modelo de mora | 297 |
| Reducción potencial de demanda en punta | 2,0 MW |
| Ahorro energético potencial anual | 15,9 GWh |
| Ahorro económico potencial anual | $12.909 millones COP |
| Hogares en riesgo ante un alza tarifaria del 20%, sin y con plan | 45% → 32% |
| Compensación promedio del alza tarifaria | 51% |

> Los indicadores de impacto energético y económico corresponden al escenario base extrapolado a una población hipotética de 100.000 clientes. Son estimaciones condicionadas a los supuestos del proyecto, no resultados observados ni pronósticos oficiales de EPM.

## Arquitectura de la solución

```mermaid
flowchart TD
    A[Datos oficiales del reto] --> B[ETL y EDA]
    B --> C[Ingeniería de características]
    C --> D[Perfiles de consumo - K-Means]
    C --> E[Salud de pago - Machine Learning]
    D --> F[Índice de Comportamiento Energético - AHP]
    E --> F
    F --> G[Portafolio personalizado]
    G --> H[Escenarios de El Niño]
```

## Metodología

### 1. Perfiles de consumo

Se realiza un proceso de limpieza, análisis exploratorio e ingeniería de características sobre los datos de consumo energético.

Mediante K-Means se identifican tres perfiles de hogares, considerando el nivel de consumo, la carga base, la distribución horaria, la regularidad y el comportamiento durante las horas punta.

![Perfiles de consumo](salidas/perfiles/03_curvas_segmentos.png)

### 2. Salud de pago

Se evalúan modelos de clasificación para estimar el riesgo de mora, utilizando información de facturación e historial de pagos.

La validación se realiza mediante GroupKFold de cinco particiones, manteniendo separados los hogares de entrenamiento y evaluación.

| Modelo | ROC-AUC ↑ | PR-AUC ↑ | Brier Score ↓ |
|---|---:|---:|---:|
| **Regresión logística** | 0.638 | **0.438** | **0.164** |
| Árbol de decisión | 0.540 | 0.263 | 0.291 |
| Random Forest | **0.667** | 0.374 | 0.189 |
| Logística + hogar | 0.590 | 0.404 | 0.178 |
| Bosque + hogar | 0.592 | 0.327 | 0.199 |
| Baseline histórico | 0.596 | 0.421 | 0.172 |

Se selecciona la regresión logística por su interpretabilidad, mayor PR-AUC y menor Brier Score entre las alternativas evaluadas.

Dado que su capacidad predictiva es moderada, la probabilidad de mora se utiliza como un componente del ICE y no como un criterio único de decisión.

El riesgo por hogar se calcula promediando las predicciones fuera de muestra de sus últimas seis facturas evaluables, o menos si no dispone de suficientes registros.

El modelo final entrenado se encuentra disponible en `models/mora_logistica.pkl`, junto con su pipeline de preprocesamiento y las variables requeridas para realizar inferencias.

### 3. Índice de Comportamiento Energético (ICE)

El ICE integra cinco subíndices normalizados entre 0 y 100, ponderados mediante el Proceso Analítico Jerárquico (AHP).

| Subíndice | Peso AHP |
|---|---:|
| Eficiencia base | 20,97% |
| Gestión de punta | 32,76% |
| Regularidad | 11,03% |
| Calidad técnica | 11,03% |
| Salud de pago | 24,22% |

La gestión de punta recibe el mayor peso debido a su relevancia estratégica ante escenarios de El Niño.

Se comparan cuatro métodos de ponderación: criterio de negocio, AHP, entropía e híbrido.

**Consistencia y sensibilidad**

- Razón de consistencia AHP (CR): 0,0088, inferior al límite de referencia de 0,10.
- Simulaciones de sensibilidad: 1.000.
- Variación relativa de los pesos: ±10%.
- Correlación media del ranking: 0,9906.
- Correlación mínima del ranking: 0,9752.

El análisis de sensibilidad, realizado sobre los subíndices exportados, muestra una alta estabilidad del ranking frente a pequeñas variaciones en los pesos.

Los hogares se clasifican en niveles bajo, medio y alto mediante terciles dentro de la muestra.

![ICE por hogar](salidas/ice/01_ice_por_hogar.png)

### 4. Portafolio personalizado

Se implementa un sistema de recomendaciones basado en reglas explicables, considerando seis alternativas:

- Eficiencia energética.
- Energía solar.
- Solar con baterías.
- Solar comunitaria y respuesta de la demanda.
- EPM a tu puerta.
- Energía prepago.

Las recomendaciones se priorizan según el ahorro económico estimado, la adopción asumida y la reducción potencial de demanda en punta.

Se seleccionan hasta tres productos por hogar, con un límite de ahorro energético combinado del 40% de su consumo anual.

**Caso de aplicación: hogar H22**

| Indicador | Resultado |
|---|---:|
| ICE | 50,9 / 100 |
| Nivel | Bajo |
| Probabilidad estimada de mora | 35,2% |
| Ahorro energético potencial | 415 kWh/año |
| Reducción potencial de consumo | 17% |
| Ahorro económico potencial | $442.480 COP/año |

Productos recomendados: eficiencia energética, energía prepago y solar comunitaria.

Los ahorros corresponden a la adopción completa del portafolio recomendado.

[Consultar ficha del hogar H22](salidas/fichas/H22.md) · [Consultar todas las fichas](salidas/fichas/fichas_todas.md)

### 5. Estrategia ante El Niño

Se simulan tres escenarios de adopción del portafolio: conservador, base y optimista, considerando incrementos tarifarios del 10% y 20%.

Se cuantifica el impacto potencial sobre la demanda en punta, el ahorro energético, el ahorro económico y el riesgo de mora asociado al incremento tarifario.

En el escenario base, extrapolado a 100.000 clientes, se estima una reducción de 2 MW en punta y un ahorro anual de 15,9 GWh.

![Escenarios de El Niño](salidas/elnino/01_aporte_elnino.png)

[Consultar resumen de resultados](salidas/resumen_pitch.md)

## Tecnologías utilizadas

- Python: desarrollo del pipeline.
- Pandas y NumPy: procesamiento y análisis de datos.
- Scikit-learn: segmentación, clasificación y validación.
- Matplotlib: visualización de resultados.
- AHP: análisis de decisión multicriterio.


## Estructura del repositorio

```text
ice-hogar/
├── ice/
│   ├── __init__.py
│   ├── config.py
│   ├── etl.py
│   ├── features.py
│   ├── eda.py
│   ├── perfiles.py
│   ├── mora.py
│   ├── ice.py
│   ├── portafolio.py
│   ├── elnino.py
│   └── main.py
├── models/
│   └── mora_logistica.pkl
├── salidas/
│   ├── eda/
│   ├── perfiles/
│   ├── mora/
│   ├── ice/
│   ├── fichas/
│   ├── elnino/
│   └── resumen_pitch.md
├── requirements.txt
├── .gitignore
└── README.md
```

## Instalación y ejecución

### 1. Clonar el repositorio

```bash
git clone URL_DEL_REPOSITORIO
cd ice-hogar
```

### 2. Crear y activar un entorno virtual

```bash
python -m venv venv
```

Windows (PowerShell):

```powershell
.\venv\Scripts\Activate.ps1
```

Linux o macOS:

```bash
source venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4. Configurar los datos

Ubicar los cinco archivos CSV oficiales del reto en la carpeta `datos-reto/`, dentro de la raíz del proyecto.

Los datos originales no se distribuyen en este repositorio por motivos de confidencialidad.

### 5. Ejecutar la solución

```bash
python -m ice.main todo
```

Todos los comandos deben ejecutarse desde la raíz del proyecto.

Para especificar una ubicación diferente de los datos:

```bash
python -m ice.main todo --data-dir "RUTA_DE_LOS_DATOS"
```

## Ejecución por etapas

| Etapa | Comando | Resultados locales |
|---|---|---|
| ETL | `python -m ice.main etl` | Variables de hogares y facturas |
| EDA | `python -m ice.main eda` | Análisis exploratorio |
| Perfiles | `python -m ice.main perfiles` | Segmentación de hogares |
| Mora | `python -m ice.main mora` | Métricas y modelo entrenado |
| ICE | `python -m ice.main ice` | Índice por hogar |
| Portafolio | `python -m ice.main portafolio` | Recomendaciones y fichas |
| El Niño | `python -m ice.main elnino` | Escenarios de impacto |

Cada etapa reutiliza los resultados de las anteriores cuando corresponde. El ETL almacena una caché local para evitar repetir el procesamiento.

**Parámetros opcionales:**

| Parámetro | Descripción |
|---|---|
| `--k` | Número de clusters |
| `--modelo` | logistica, arbol o bosque |
| `--pesos` | negocio, ahp, entropia o hibrido |
| `--data-dir` | Ubicación de los datos |
| `--force` | Recalcular el ETL |

Para reproducir el entrenamiento del modelo seleccionado:

```bash
python -m ice.main mora --modelo logistica
```


## Supuestos y limitaciones

Los parámetros y supuestos de la solución se centralizan en `ice/config.py`.

| Parámetro | Valor |
|---|---|
| Franja de punta | 18:00–22:00 |
| Umbral de riesgo de mora | 35% |
| Máximo de productos por hogar | 3 |
| Tope de ahorro combinado | 40% |
| Población de extrapolación | 100.000 clientes |
| Factor de coincidencia en punta | 0,85 |
| Multiplicadores de adopción | 0,5 / 1,0 / 1,5 |
| Incrementos tarifarios simulados | 10% y 20% |
| Sensibilidad relativa de mora | 3,0 |
| Semilla aleatoria | 42 |

Consideraciones:

- La franja de punta es una referencia común; cada hogar puede presentar un horario de máximo consumo diferente.
- Se diferencia la mora analítica, que considera pagos tardíos y obligaciones vencidas, de la mora oficial a la fecha de corte.
- Las categorías inferidas del ajuste tarifario no representan estratos oficialmente identificados.
- Las tasas de ahorro y adopción por producto son supuestos de simulación.
- El ahorro económico puede incluir intereses de mora potencialmente evitados.
- La muestra de 22 hogares limita la generalización de los resultados.
- El ICE es relativo a la población analizada y requiere recalibración para otras poblaciones.
- El modelo de mora requiere validación temporal y sobre una muestra más amplia antes de su implementación.
- La extrapolación a 100.000 clientes es ilustrativa y no corresponde a una cifra oficial de EPM.
- Las recomendaciones requieren validación técnica, comercial y económica antes de su implementación.

## Datos y confidencialidad

En cumplimiento de los lineamientos de la Hackatón Innóvate Grupo EPM 2026, este repositorio no incluye los archivos originales del reto, registros individuales de consumo o facturación, archivos intermedios de procesamiento ni la caché del ETL.

Se publica el código fuente, los algoritmos, el modelo entrenado, la metodología, las visualizaciones revisadas y los resultados derivados mediante identificadores anonimizados de hogares (H01–H22).

Los archivos CSV generados por el pipeline se mantienen localmente. La reproducción completa de los resultados requiere acceso a los cinco conjuntos de datos oficiales proporcionados por la organización.

## Referencias

- Documentación y conjuntos de datos oficiales de la Hackatón Innóvate Grupo EPM 2026.
- Saaty, T. L. (1980). *The Analytic Hierarchy Process*. McGraw-Hill.
- [Scikit-learn — Documentación oficial](https://scikit-learn.org/stable/)
- [Pandas — Documentación oficial](https://pandas.pydata.org/docs/)
- [NumPy — Documentación oficial](https://numpy.org/doc/)
- [Matplotlib — Documentación oficial](https://matplotlib.org/stable/)

---

**ICE Hogar — Cada hogar con su puntaje, su oportunidad y su aporte.**

Desarrollado para la Hackatón Innóvate Grupo EPM 2026.