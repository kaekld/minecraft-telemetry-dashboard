import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from analytics import (
    FEATURES_FOR_MODEL,
    SEGMENT_ACTIONS,
    clean_data,
    fit_segments,
    silhouette_table,
    tukey_bounds,
    welch_test,
)
from generate_dataset import create_dataset

st.set_page_config(
    page_title="Telemetría de Servidor Minecraft | INC-2505",
    layout="wide",
)

# --- Carga de datos ---
@st.cache_data
def load_data() -> pd.DataFrame:
    try:
        df = pd.read_csv("minecraft_telemetry.csv")
    except FileNotFoundError:
        df = create_dataset()
    return df

df_raw = load_data()

# --- Barra lateral (controles interactivos, U6) ---
st.sidebar.header("Filtros y parámetros")
selected_profiles = st.sidebar.multiselect(
    "Perfil operativo del servidor",
    options=sorted(df_raw["server_profile"].unique()),
    default=sorted(df_raw["server_profile"].unique()),
)
cap_percentile = st.sidebar.slider(
    "Percentil superior para winsorización (capping)",
    min_value=90,
    max_value=99,
    value=95,
    step=1,
)
k_clusters = st.sidebar.slider(
    "Número de segmentos K-means (k)",
    min_value=2,
    max_value=5,
    value=3,
    step=1,
)

df_filtered = df_raw[df_raw["server_profile"].isin(selected_profiles)].copy()

if df_filtered.empty:
    st.warning("Selecciona al menos un perfil operativo para analizar.")
    st.stop()

# --- U3: Limpieza y transformación (antes vs. después) ---
df_clean = clean_data(df_filtered, cap_percentile)

# --- Encabezado narrativo (Data Storytelling, U6) ---
st.title("Los picos de MSPT en horario pico se concentran en cargas altas de chunks y entidades")
st.caption(
    "Proyecto final INC-2505 · Análisis técnico de rendimiento en servidor multijugador Minecraft (datos anonimizados por ventana de 5 min)."
)

# --- Franja superior: KPIs ejecutivos con contexto ---
col1, col2, col3, col4 = st.columns(4)
mean_mspt_clean = df_clean["mspt_clean"].mean()
pct_lag = (df_clean["mspt"] > 50.0).mean() * 100
pico_mspt = df_clean.loc[df_clean["time_slot"] == "Pico", "mspt_clean"].mean()
valle_mspt = df_clean.loc[df_clean["time_slot"] == "Valle", "mspt_clean"].mean()

col1.metric("MSPT promedio (limpio)", f"{mean_mspt_clean:.2f} ms", delta=f"{mean_mspt_clean - 50:.2f} ms vs umbral 50 ms", delta_color="inverse")
col2.metric("Ventanas con caída (<20 TPS)", f"{pct_lag:.1f} %", help="Porcentaje de muestras donde MSPT superó 50.0 ms")
col3.metric("MSPT Horario Pico vs Valle", f"{pico_mspt:.1f} ms", delta=f"+{pico_mspt - valle_mspt:.1f} ms sobre Valle", delta_color="inverse")
col4.metric("Muestras analizadas", f"{len(df_clean)}", delta=f"{df_filtered['mspt'].isna().sum()} nulos imputados")

st.divider()

# --- Pestañas organizadas por unidad de la rúbrica ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Situación y Ética (U1)",
    "2. Descriptiva y Tukey IQR (U2)",
    "3. Limpieza Antes/Después (U3)",
    "4. Inferencia y Regresión (U4)",
    "5. Segmentación K-Means y Acción (U5-U6)",
])

# === TAB 1: U1 ===
with tab1:
    st.subheader("Pregunta de decisión y protocolo ético")
    st.markdown(
        """
        - **Pregunta de decisión:** ¿Qué métricas operativas explican mejor la degradación del *tick rate* (MSPT > 50 ms) y en qué escenarios conviene ajustar la distancia de simulación, limpiar entidades o programar reinicios?
        - **Descripción del dataset:** Registros por ventana de 5 minutos con variables discretas (`players_online`, `loaded_chunks`, `active_entities`), continuas (`ram_usage_gb`, `mspt`, `tps`) y categóricas (`time_slot`, `server_profile`).
        - **Protocolo ético y privacidad:** Ningún registro almacena nombres de usuario, UUIDs, coordenadas personales ni direcciones IP; cada ventana se identifica exclusivamente mediante `sample_id` anónimo para uso estrictamente técnico.
        """
    )
    st.dataframe(df_filtered.head(10), use_container_width=True)

# === TAB 2: U2 ===
with tab2:
    st.subheader("Distribución de MSPT y detección de anomalías con regla de Tukey (IQR)")
    s = df_filtered["mspt"].dropna()
    q1, q3, iqr, lim_inf, lim_sup = tukey_bounds(s)
    outliers_tukey = df_filtered[(df_filtered["mspt"] < lim_inf) | (df_filtered["mspt"] > lim_sup)]

    stats_table = (
        df_filtered.groupby("time_slot")["mspt"]
        .agg(
            Media="mean",
            Mediana="median",
            Desv_Estandar="std",
            Minimo="min",
            Maximo="max",
        )
        .assign(Rango=lambda d: d["Maximo"] - d["Minimo"])
        .round(2)
    )
    st.dataframe(stats_table, use_container_width=True)
    st.info(
        f"Regla de Tukey en MSPT crudo: Q1 = {q1:.2f} ms, Q3 = {q3:.2f} ms, IQR = {iqr:.2f} ms. "
        f"Límite superior = {lim_sup:.2f} ms → se detectaron **{len(outliers_tukey)} anomalías**."
    )

    c1, c2 = st.columns(2)
    fig_hist = px.histogram(
        df_filtered,
        x="mspt",
        color="time_slot",
        nbins=25,
        barmode="overlay",
        title="El horario Pico desplaza la distribución de MSPT hacia la zona de lag (>50 ms)",
        color_discrete_map={"Valle": "#94a3b8", "Pico": "#dc2626"},
    )
    fig_hist.add_vline(x=50, line_dash="dash", line_color="#1e293b", annotation_text="Umbral 50 ms")
    fig_hist.update_layout(plot_bgcolor="white")
    c1.plotly_chart(fig_hist, use_container_width=True)

    fig_box = px.box(
        df_filtered,
        x="time_slot",
        y="mspt",
        color="time_slot",
        points="outliers",
        title="Comparativa por franja: los valores atípicos se concentran en horario Pico",
        color_discrete_map={"Valle": "#94a3b8", "Pico": "#dc2626"},
    )
    fig_box.update_layout(plot_bgcolor="white", showlegend=False)
    c2.plotly_chart(fig_box, use_container_width=True)

# === TAB 3: U3 ===
with tab3:
    st.subheader("Impacto de la limpieza: antes vs. después")
    st.markdown(
        """
        - **Imputación por mediana:** Se eligió la mediana en lugar de la media porque los picos extremos de *lag* sesgan el promedio hacia arriba.
        - **Winsorización (*capping*):** Se acotan picos aislados al percentil seleccionado para evitar que fallos puntuales distorsionen la regresión y el agrupamiento sin eliminar registros temporales.
        - **Estandarización (*Z-score*):** Se escalan `loaded_chunks`, `entities_clean` y `mspt_clean` ($\mu=0, \sigma=1$) para que *K-means* no quede dominado por `active_entities` debido a su mayor magnitud numérica.
        """
    )

    comp_df = pd.DataFrame({
        "Métrica": ["Media MSPT (ms)", "Mediana MSPT (ms)", "Desv. Estándar MSPT (ms)", "Máximo MSPT (ms)", "Valores nulos"],
        "Antes (crudo)": [
            round(df_filtered["mspt"].mean(), 2),
            round(df_filtered["mspt"].median(), 2),
            round(df_filtered["mspt"].std(), 2),
            round(df_filtered["mspt"].max(), 2),
            int(df_filtered["mspt"].isna().sum()),
        ],
        "Después (limpio)": [
            round(df_clean["mspt_clean"].mean(), 2),
            round(df_clean["mspt_clean"].median(), 2),
            round(df_clean["mspt_clean"].std(), 2),
            round(df_clean["mspt_clean"].max(), 2),
            int(df_clean["mspt_clean"].isna().sum()),
        ],
    })
    st.dataframe(comp_df, use_container_width=True)

    fig_clean = go.Figure()
    fig_clean.add_trace(go.Box(y=df_filtered["mspt"], name="Antes (crudo)", marker_color="#94a3b8"))
    fig_clean.add_trace(go.Box(y=df_clean["mspt_clean"], name="Después (imputado + winsorizado)", marker_color="#2563eb"))
    fig_clean.update_layout(
        title="La winsorización reduce la dispersión extrema sin alterar la tendencia central",
        yaxis_title="MSPT (ms)",
        plot_bgcolor="white",
    )
    st.plotly_chart(fig_clean, use_container_width=True)

# === TAB 4: U4 ===
with tab4:
    st.subheader("Prueba t de Student (IC 95 %) y regresión lineal simple")

    g_pico = df_clean.loc[df_clean["time_slot"] == "Pico", "mspt_clean"]
    g_valle = df_clean.loc[df_clean["time_slot"] == "Valle", "mspt_clean"]

    if len(g_pico) > 1 and len(g_valle) > 1:
        t_res, diff_mean, ci_low, ci_high = welch_test(g_pico, g_valle)

        st.markdown(
            f"""
            **1. Prueba t de Welch (MSPT Pico vs. Valle)**
            - $H_0$: No existe diferencia en el MSPT promedio entre horario Pico y Valle ($\\mu_{{Pico}} = \\mu_{{Valle}}$).
            - $H_1$: El MSPT promedio difiere entre ambos horarios ($\\mu_{{Pico}} \\neq \\mu_{{Valle}}$).
            - **Resultado:** $t = {t_res.statistic:.3f}$, $p = {t_res.pvalue:.2e}$, diferencia media $= {diff_mean:.2f}\\text{{ ms}}$ (IC 95 %: $[{ci_low:.2f}, {ci_high:.2f}]\\text{{ ms}}$).
            """
        )

    # Regresión lineal simple: loaded_chunks -> mspt_clean
    reg = stats.linregress(df_clean["loaded_chunks"], df_clean["mspt_clean"])
    st.markdown(
        f"""
        **2. Regresión lineal simple (`loaded_chunks` $\\rightarrow$ `mspt_clean`)**
        - Ecuación estimada: $\\widehat{{\\text{{MSPT}}}} = {reg.intercept:.2f} + {reg.slope:.4f} \\cdot \\text{{Chunks}}$
        - Coeficiente de Pearson: $r = {reg.rvalue:.3f}$ ($R^2 = {reg.rvalue**2:.3f}$, $p = {reg.pvalue:.2e}$).
        - **Limitación analítica:** Aunque existe una asociación lineal positiva fuerte, **correlación no implica causalidad directa**; el aumento de MSPT también depende de entidades activas, *tile entities* de *mods* y ciclos de recolección de basura (GC) de Java.
        """
    )

    fig_reg = px.scatter(
        df_clean,
        x="loaded_chunks",
        y="mspt_clean",
        color="time_slot",
        trendline="ols",
        title=f"Cada 100 chunks adicionales se asocian con +{reg.slope * 100:.2f} ms en MSPT (r = {reg.rvalue:.2f})",
        labels={"loaded_chunks": "Chunks cargados", "mspt_clean": "MSPT limpio (ms)"},
        color_discrete_map={"Valle": "#94a3b8", "Pico": "#2563eb"},
    )
    fig_reg.add_hline(y=50, line_dash="dash", line_color="#dc2626", annotation_text="Límite 20 TPS (50 ms)")
    fig_reg.update_layout(plot_bgcolor="white")
    st.plotly_chart(fig_reg, use_container_width=True)

# === TAB 5: U5 y U6 ===
with tab5:
    st.subheader("Segmentación operativa con K-Means y plan de acción")

    # Evaluación del coeficiente de silueta para k = 2..5
    X_cluster = df_clean[[f"{c}_z" for c in FEATURES_FOR_MODEL]].values
    sil_df = silhouette_table(X_cluster)

    c_sil, c_seg = st.columns([1, 2])
    fig_sil = px.bar(
        sil_df,
        x="k",
        y="Coeficiente de silueta",
        text="Coeficiente de silueta",
        title="Selección de k mediante coeficiente de silueta",
    )
    fig_sil.update_traces(marker_color=["#2563eb" if k_val == k_clusters else "#cbd5e1" for k_val in sil_df["k"]])
    fig_sil.update_layout(plot_bgcolor="white")
    c_sil.plotly_chart(fig_sil, use_container_width=True)

    # Ajuste del modelo con el k elegido y etiquetado de segmentos
    df_clean = fit_segments(df_clean, k_clusters)

    fig_clusters = px.scatter(
        df_clean,
        x="loaded_chunks",
        y="mspt_clean",
        color="Segmento",
        size="active_entities",
        title="Segmentos operativos del servidor según chunks, entidades y MSPT",
        labels={"loaded_chunks": "Chunks cargados", "mspt_clean": "MSPT limpio (ms)"},
    )
    fig_clusters.add_hline(y=50, line_dash="dash", line_color="#dc2626")
    fig_clusters.update_layout(plot_bgcolor="white")
    c_seg.plotly_chart(fig_clusters, use_container_width=True)

    summary_segments = (
        df_clean.groupby("Segmento")
        .agg(
            Ventanas=("sample_id", "count"),
            Chunks_Prom=("loaded_chunks", "mean"),
            Entidades_Prom=("entities_clean", "mean"),
            MSPT_Prom=("mspt_clean", "mean"),
        )
        .round(1)
        .reset_index()
    )
    summary_segments["Acción técnica recomendada"] = summary_segments["Segmento"].map(SEGMENT_ACTIONS)
    st.dataframe(summary_segments, use_container_width=True)

    st.success(
        "**Recomendación ejecutiva final:** Configurar un ajuste dinámico de distancia de simulación en horario Pico (17:00–23:00) y programar limpieza periódica de entidades cuando las ventanas entren en el segmento de *Estrés crítico* (>50 ms MSPT), evitando caídas perceptibles de TPS sin afectar la experiencia en horario Valle."
    )
