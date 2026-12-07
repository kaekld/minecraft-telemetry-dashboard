"""Autochequeo mínimo de analytics.py. Ejecutar: python3 test_analytics.py"""
import numpy as np

from analytics import (
    FEATURES_FOR_MODEL,
    SEGMENT_NAMES,
    clean_data,
    fit_segments,
    silhouette_table,
    tukey_bounds,
    welch_test,
)
from generate_dataset import create_dataset

df = create_dataset()
clean = clean_data(df, 95)

# Limpieza: misma cantidad de filas, sin nulos, capping dentro de percentiles
assert len(clean) == len(df)
assert clean["mspt"].isna().sum() == 0
assert clean["ram_usage_gb"].isna().sum() == 0
assert clean["mspt_clean"].max() <= np.percentile(clean["mspt"], 95) + 1e-9
assert clean["mspt_clean"].min() >= np.percentile(clean["mspt"], 5) - 1e-9
assert all(f"{c}_z" in clean.columns for c in FEATURES_FOR_MODEL)

# Tukey: los límites envuelven a los cuartiles
_, _, _, lim_inf, lim_sup = tukey_bounds(df["mspt"].dropna())
assert lim_inf < lim_sup

# Welch: devuelve estadístico, diferencia e IC coherentes
a, b = clean.loc[clean["time_slot"] == "Pico", "mspt_clean"], clean.loc[clean["time_slot"] == "Valle", "mspt_clean"]
t_res, diff, ci_low, ci_high = welch_test(a, b)
assert ci_low <= diff <= ci_high
assert 0.0 <= t_res.pvalue <= 1.0

# Silueta: una fila por cada k válido
assert list(silhouette_table(clean[[f"{c}_z" for c in FEATURES_FOR_MODEL]].values)["k"]) == [2, 3, 4, 5]

# Segmentos: etiquetas conocidas y monotónicas en MSPT
seg = fit_segments(clean, 3)
assert set(seg["Segmento"]).issubset(set(SEGMENT_NAMES))
means = seg.groupby("Segmento")["mspt_clean"].mean()
assert list(means.sort_values().index) == SEGMENT_NAMES[:3]

print("OK: analytics.py pasa el autochequeo")
