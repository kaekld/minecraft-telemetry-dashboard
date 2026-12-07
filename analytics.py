"""Lógica de análisis pura (sin Streamlit): limpieza, estadística y segmentación."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES_FOR_MODEL = ["loaded_chunks", "entities_clean", "mspt_clean"]

SEGMENT_NAMES = [
    "Operación fluida (baja carga)",
    "Carga intermedia (exploración activa)",
    "Estrés crítico (riesgo de caída de TPS)",
    "Sobrecarga extrema",
    "Saturación puntual",
]

SEGMENT_ACTIONS = {
    "Operación fluida (baja carga)": "Mantener parámetros actuales; ventana óptima para respaldos automáticos.",
    "Carga intermedia (exploración activa)": "Limitar distancia de simulación a 8 chunks y pre-generar terreno en rutas frecuentes.",
    "Estrés crítico (riesgo de caída de TPS)": "Ejecutar limpieza de ítems/entidades huérfanas, auditar granjas/mods pesados y programar reinicio preventivo.",
    "Sobrecarga extrema": "Reducir distancia de visión dinámicamente y restringir generación de nuevos chunks.",
    "Saturación puntual": "Inspeccionar perfilador (Spark) para aislar el mod o chunk responsable del pico.",
}


def clean_data(df: pd.DataFrame, cap_percentile: int) -> pd.DataFrame:
    """Imputa por mediana, aplica winsorización y agrega columnas Z-score."""
    out = df.copy()

    for col in ["mspt", "ram_usage_gb"]:
        out[col] = out[col].fillna(out[col].median())

    for raw, clean in [("mspt", "mspt_clean"), ("active_entities", "entities_clean")]:
        upper = np.percentile(out[raw], cap_percentile)
        lower = np.percentile(out[raw], 100 - cap_percentile)
        out[clean] = out[raw].clip(lower=lower, upper=upper)

    scaled = StandardScaler().fit_transform(out[FEATURES_FOR_MODEL])
    df_z = pd.DataFrame(scaled, columns=[f"{c}_z" for c in FEATURES_FOR_MODEL], index=out.index)
    return pd.concat([out, df_z], axis=1)


def tukey_bounds(series: pd.Series):
    """Devuelve Q1, Q3, IQR y los límites de Tukey 1.5*IQR."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1, q3, iqr, q1 - 1.5 * iqr, q3 + 1.5 * iqr


def welch_test(a: pd.Series, b: pd.Series):
    """Prueba t de Welch con IC 95 % para la diferencia de medias."""
    res = stats.ttest_ind(a, b, equal_var=False)
    diff_mean = a.mean() - b.mean()
    se_diff = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    df_welch = (a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) ** 2 / (
        ((a.var(ddof=1) / len(a)) ** 2) / (len(a) - 1)
        + ((b.var(ddof=1) / len(b)) ** 2) / (len(b) - 1)
    )
    ci_low, ci_high = stats.t.interval(0.95, df=df_welch, loc=diff_mean, scale=se_diff)
    return res, diff_mean, ci_low, ci_high


def silhouette_table(X: np.ndarray, k_max: int = 5) -> pd.DataFrame:
    """Coeficiente de silueta para cada k válido en 2..k_max."""
    rows = []
    for k in range(2, k_max + 1):
        if k >= len(X):
            break
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
        rows.append({"k": k, "Coeficiente de silueta": round(silhouette_score(X, labels), 4)})
    return pd.DataFrame(rows)


def fit_segments(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Ajusta K-means y etiqueta cada fila con un nombre de segmento legible."""
    X = df[[f"{c}_z" for c in FEATURES_FOR_MODEL]].values
    out = df.copy()
    out["cluster"] = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)

    order = out.groupby("cluster")["mspt_clean"].mean().sort_values().index.tolist()
    label_map = {old_id: SEGMENT_NAMES[i] for i, old_id in enumerate(order)}
    out["Segmento"] = out["cluster"].map(label_map)
    return out
