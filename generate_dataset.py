import numpy as np
import pandas as pd

def create_dataset(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 240
    timestamps = pd.date_range("2026-11-20 08:00:00", periods=n, freq="5min")
    hours = timestamps.hour

    time_slot = np.where((hours >= 17) & (hours <= 23), "Pico", "Valle")
    profiles = []
    players = []
    chunks = []
    entities = []
    ram = []
    mspt = []

    for slot in time_slot:
        if slot == "Valle":
            prof = rng.choice(["Normal", "Exploracion"], p=[0.75, 0.25])
            p = int(rng.integers(1, 5))
            c = int(rng.normal(380 if prof == "Normal" else 560, 65))
            e = int(c * rng.uniform(1.25, 1.55) + rng.normal(0, 40))
            r = round(4.4 + (c / 1000) * 2.4 + rng.normal(0, 0.25), 2)
            tick = 14.0 + 0.028 * c + 0.006 * e + rng.normal(0, 2.2)
        else:
            prof = rng.choice(["Normal", "Exploracion", "Evento"], p=[0.40, 0.35, 0.25])
            p = int(rng.integers(5, 12))
            base_c = {"Normal": 720, "Exploracion": 960, "Evento": 1080}[prof]
            c = int(rng.normal(base_c, 95))
            e = int(c * rng.uniform(1.55, 2.15) + rng.normal(0, 75))
            r = round(5.2 + (c / 1000) * 2.5 + rng.normal(0, 0.30), 2)
            tick = 15.5 + 0.030 * c + 0.007 * e + rng.normal(0, 3.0)

        profiles.append(prof)
        players.append(max(1, p))
        chunks.append(max(180, c))
        entities.append(max(150, e))
        ram.append(float(np.clip(r, 3.8, 7.9)))
        mspt.append(round(max(12.0, tick), 2))

    df = pd.DataFrame({
        "sample_id": np.arange(1, n + 1),
        "timestamp": timestamps,
        "time_slot": time_slot,
        "server_profile": profiles,
        "players_online": players,
        "loaded_chunks": chunks,
        "active_entities": entities,
        "ram_usage_gb": ram,
        "mspt": mspt,
    })

    # Inyectar datos faltantes (U3: imputación por mediana)
    nan_idx = rng.choice(df.index, size=10, replace=False)
    df.loc[nan_idx[:6], "mspt"] = np.nan
    df.loc[nan_idx[6:], "ram_usage_gb"] = np.nan

    # Inyectar picos anómalos extremos (U2 Tukey / U3 winsorización)
    outlier_idx = rng.choice(df[df["time_slot"] == "Pico"].index, size=6, replace=False)
    df.loc[outlier_idx, "mspt"] = rng.uniform(82.0, 118.0, size=6).round(2)
    df.loc[outlier_idx, "active_entities"] = rng.integers(2600, 3400, size=6)

    # Calcular TPS derivado (tope 20.0 TPS cuando MSPT <= 50 ms)
    df["tps"] = np.where(df["mspt"].isna(), np.nan, np.minimum(20.0, 1000.0 / df["mspt"]).round(2))
    return df

if __name__ == "__main__":
    data = create_dataset()
    data.to_csv("minecraft_telemetry.csv", index=False)
    print("Dataset generado: minecraft_telemetry.csv", data.shape)
