# ============================================================
# APP STREAMLIT: SIMULACIÓN MONTE CARLO PARA PÉRDIDAS ACTUARIALES
# Autor: material didáctico para Ciencias Actuariales
# Despliegue: Streamlit Cloud
# ============================================================

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------------------
# Configuración general de la página
# ------------------------------------------------------------
st.set_page_config(
    page_title="Monte Carlo Actuarial",
    page_icon="📊",
    layout="wide"
)

sns.set_theme(style="whitegrid")

# ------------------------------------------------------------
# Funciones principales
# ------------------------------------------------------------

def simular_perdidas(
    lambda_siniestros: float,
    media_log: float,
    desviacion_log: float,
    num_simulaciones: int,
    semilla: int
):
    """
    Simula pérdidas agregadas anuales mediante Monte Carlo.

    Modelo:
    N ~ Poisson(lambda)
    Xi ~ Lognormal(media_log, desviacion_log)
    S = X1 + X2 + ... + XN

    Retorna:
    - DataFrame con pérdida total por simulación
    - DataFrame con resumen estadístico
    """
    rng = np.random.default_rng(semilla)

    perdidas = np.empty(num_simulaciones)
    siniestros = np.empty(num_simulaciones, dtype=int)

    for i in range(num_simulaciones):
        n = rng.poisson(lambda_siniestros)
        montos = rng.lognormal(mean=media_log, sigma=desviacion_log, size=n)
        perdidas[i] = montos.sum()
        siniestros[i] = n

    df = pd.DataFrame({
        "simulacion": np.arange(1, num_simulaciones + 1),
        "numero_siniestros": siniestros,
        "perdida_total": perdidas
    })

    resumen = pd.DataFrame({
        "Indicador": [
            "Pérdida media esperada",
            "Mediana",
            "Desviación estándar",
            "Percentil 90",
            "Percentil 95",
            "VaR 99%",
            "Pérdida máxima simulada"
        ],
        "Valor": [
            np.mean(perdidas),
            np.median(perdidas),
            np.std(perdidas),
            np.percentile(perdidas, 90),
            np.percentile(perdidas, 95),
            np.percentile(perdidas, 99),
            np.max(perdidas)
        ]
    })

    return df, resumen


def formato_monetario(x):
    return f"{x:,.2f}"


def interpretar_resultados(resumen):
    media = resumen.loc[resumen["Indicador"] == "Pérdida media esperada", "Valor"].iloc[0]
    p95 = resumen.loc[resumen["Indicador"] == "Percentil 95", "Valor"].iloc[0]
    var99 = resumen.loc[resumen["Indicador"] == "VaR 99%", "Valor"].iloc[0]

    return f"""
    Bajo los supuestos seleccionados, la pérdida media esperada es aproximadamente **{formato_monetario(media)}**.

    El percentil 95 es **{formato_monetario(p95)}**, lo que significa que en el 95% de los años simulados la pérdida anual no supera ese valor.

    El VaR 99% es **{formato_monetario(var99)}**. En términos de gestión de riesgo, este valor puede usarse como una referencia conservadora para discutir capital económico o reservas ante escenarios extremos.

    Recordatorio actuarial: la media ayuda a presupuestar, pero los percentiles altos ayudan a sobrevivir. La media es educada; la cola de la distribución no siempre lo es.
    """

# ------------------------------------------------------------
# Barra lateral con controles
# ------------------------------------------------------------
st.sidebar.title("Parámetros del modelo")

lambda_siniestros = st.sidebar.slider(
    "Frecuencia esperada anual de siniestros λ",
    min_value=10,
    max_value=300,
    value=80,
    step=5
)

media_log = st.sidebar.slider(
    "Media logarítmica de la severidad",
    min_value=6.0,
    max_value=12.0,
    value=9.0,
    step=0.1
)

desviacion_log = st.sidebar.slider(
    "Desviación logarítmica de la severidad",
    min_value=0.1,
    max_value=2.0,
    value=0.8,
    step=0.1
)

num_simulaciones = st.sidebar.slider(
    "Número de simulaciones",
    min_value=1000,
    max_value=100000,
    value=10000,
    step=1000
)

semilla = st.sidebar.number_input(
    "Semilla aleatoria",
    min_value=1,
    max_value=999999,
    value=123,
    step=1
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Modelo: frecuencia Poisson y severidad Lognormal. "
    "La pérdida agregada anual es la suma de los montos de los siniestros simulados."
)

# ------------------------------------------------------------
# Encabezado principal
# ------------------------------------------------------------
st.title("Simulación Monte Carlo de pérdidas agregadas")
st.subheader("Aplicación actuarial para una cartera de seguros")

st.markdown(
    """
    Esta aplicación permite simular la pérdida anual de una cartera de seguros. 
    El número de siniestros se modela con una distribución **Poisson** y el costo individual de los siniestros con una distribución **Lognormal**.

    El objetivo es estimar indicadores como pérdida esperada, percentiles de riesgo y **VaR 99%**.
    """
)

# ------------------------------------------------------------
# Simulación
# ------------------------------------------------------------
df, resumen = simular_perdidas(
    lambda_siniestros=lambda_siniestros,
    media_log=media_log,
    desviacion_log=desviacion_log,
    num_simulaciones=num_simulaciones,
    semilla=semilla
)

resumen_formateado = resumen.copy()
resumen_formateado["Valor"] = resumen_formateado["Valor"].apply(formato_monetario)

media = resumen.loc[resumen["Indicador"] == "Pérdida media esperada", "Valor"].iloc[0]
p95 = resumen.loc[resumen["Indicador"] == "Percentil 95", "Valor"].iloc[0]
var99 = resumen.loc[resumen["Indicador"] == "VaR 99%", "Valor"].iloc[0]

# ------------------------------------------------------------
# Métricas principales
# ------------------------------------------------------------
st.markdown("### Indicadores principales")

col1, col2, col3 = st.columns(3)
col1.metric("Pérdida media esperada", formato_monetario(media))
col2.metric("Percentil 95", formato_monetario(p95))
col3.metric("VaR 99%", formato_monetario(var99))

st.dataframe(resumen_formateado, use_container_width=True)

# ------------------------------------------------------------
# Tabs con gráficos
# ------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Distribución",
    "Densidad y VaR",
    "Boxplot",
    "Convergencia",
    "Frecuencia vs pérdida"
])

with tab1:
    st.markdown("#### Histograma de pérdidas anuales simuladas")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(df["perdida_total"], bins=50, kde=True, ax=ax)
    ax.axvline(media, linestyle="--", label="Media")
    ax.axvline(p95, linestyle="--", label="Percentil 95")
    ax.axvline(var99, linestyle="--", label="VaR 99%")
    ax.set_title("Distribución simulada de pérdidas anuales")
    ax.set_xlabel("Pérdida anual")
    ax.set_ylabel("Frecuencia")
    ax.legend()
    st.pyplot(fig)

with tab2:
    st.markdown("#### Curva de densidad con zona de riesgo extremo")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.kdeplot(df["perdida_total"], fill=True, ax=ax)
    ax.axvline(var99, linestyle="--", label="VaR 99%")
    ax.fill_betweenx(
        y=[0, ax.get_ylim()[1]],
        x1=var99,
        x2=df["perdida_total"].max(),
        alpha=0.15
    )
    ax.set_title("Densidad estimada de pérdidas y cola extrema")
    ax.set_xlabel("Pérdida anual")
    ax.set_ylabel("Densidad")
    ax.legend()
    st.pyplot(fig)

with tab3:
    st.markdown("#### Boxplot de pérdidas anuales")
    fig, ax = plt.subplots(figsize=(10, 3))
    sns.boxplot(x=df["perdida_total"], ax=ax)
    ax.set_title("Boxplot: dispersión y valores extremos")
    ax.set_xlabel("Pérdida anual")
    st.pyplot(fig)

with tab4:
    st.markdown("#### Convergencia de la pérdida media simulada")
    df_conv = df.copy()
    df_conv["media_acumulada"] = df_conv["perdida_total"].expanding().mean()

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=df_conv, x="simulacion", y="media_acumulada", ax=ax)
    ax.axhline(media, linestyle="--", label="Media final simulada")
    ax.set_title("Convergencia Monte Carlo de la pérdida media")
    ax.set_xlabel("Número de simulación")
    ax.set_ylabel("Media acumulada")
    ax.legend()
    st.pyplot(fig)

with tab5:
    st.markdown("#### Relación entre número de siniestros y pérdida total")
    muestra = df.sample(min(5000, len(df)), random_state=semilla)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.scatterplot(
        data=muestra,
        x="numero_siniestros",
        y="perdida_total",
        alpha=0.5,
        ax=ax
    )
    sns.regplot(
        data=muestra,
        x="numero_siniestros",
        y="perdida_total",
        scatter=False,
        ax=ax
    )
    ax.set_title("Frecuencia de siniestros vs pérdida total")
    ax.set_xlabel("Número de siniestros")
    ax.set_ylabel("Pérdida total")
    st.pyplot(fig)

# ------------------------------------------------------------
# Interpretación
# ------------------------------------------------------------
st.markdown("### Interpretación actuarial")
st.markdown(interpretar_resultados(resumen))

# ------------------------------------------------------------
# Escenarios comparativos
# ------------------------------------------------------------
st.markdown("### Comparación automática de escenarios")

escenarios = {
    "Base": (lambda_siniestros, media_log, desviacion_log),
    "Mayor frecuencia": (lambda_siniestros * 1.5, media_log, desviacion_log),
    "Mayor severidad": (lambda_siniestros, media_log, min(desviacion_log * 1.5, 2.0)),
}

filas = []
perdidas_escenarios = []

for nombre, params in escenarios.items():
    df_e, resumen_e = simular_perdidas(
        lambda_siniestros=params[0],
        media_log=params[1],
        desviacion_log=params[2],
        num_simulaciones=num_simulaciones,
        semilla=semilla
    )
    filas.append({
        "Escenario": nombre,
        "Media": resumen_e.loc[resumen_e["Indicador"] == "Pérdida media esperada", "Valor"].iloc[0],
        "Percentil 95": resumen_e.loc[resumen_e["Indicador"] == "Percentil 95", "Valor"].iloc[0],
        "VaR 99%": resumen_e.loc[resumen_e["Indicador"] == "VaR 99%", "Valor"].iloc[0]
    })
    temp = df_e[["perdida_total"]].copy()
    temp["Escenario"] = nombre
    perdidas_escenarios.append(temp)

comparacion = pd.DataFrame(filas)
comparacion_display = comparacion.copy()
for col in ["Media", "Percentil 95", "VaR 99%"]:
    comparacion_display[col] = comparacion_display[col].apply(formato_monetario)

st.dataframe(comparacion_display, use_container_width=True)

perdidas_escenarios = pd.concat(perdidas_escenarios, ignore_index=True)

fig, ax = plt.subplots(figsize=(10, 5))
sns.violinplot(
    data=perdidas_escenarios,
    x="Escenario",
    y="perdida_total",
    inner="quartile",
    ax=ax
)
ax.set_title("Comparación de escenarios mediante violin plot")
ax.set_xlabel("Escenario")
ax.set_ylabel("Pérdida total")
st.pyplot(fig)

# ------------------------------------------------------------
# Descarga de resultados
# ------------------------------------------------------------
st.markdown("### Descargar resultados")

csv = df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Descargar simulaciones en CSV",
    data=csv,
    file_name="simulaciones_monte_carlo_actuarial.csv",
    mime="text/csv"
)

# ------------------------------------------------------------
# Actividad para estudiantes
# ------------------------------------------------------------
st.markdown("### Actividad sugerida para estudiantes")
st.markdown(
    """
    1. Aumente la frecuencia esperada de siniestros y observe el efecto en la media y el VaR.
    2. Aumente la desviación logarítmica de la severidad y analice el efecto en la cola derecha.
    3. Compare qué produce mayor riesgo: más siniestros o siniestros más variables.
    4. Explique qué implicaciones tendría esto para reservas, capital económico y reaseguro.
    5. Proponga una regla de decisión para aceptar, rechazar o reasegurar la cartera.
    """
)
