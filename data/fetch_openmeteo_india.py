"""
Fetch real multi-year hourly meteorological reanalysis data (ERA5 via Open-Meteo,
CC-BY 4.0 open license, zero API key) for 4 Indian grid zones (2022-2025) and
aggregate into daily contextual dispatch features + realized renewable availability.
"""
import hashlib
import json
import os
import time
import urllib.request
import pandas as pd
import numpy as np

ZONES = {
    "delhi":     {"lat": 28.6139, "lon": 77.2090},
    "jaipur":    {"lat": 26.9124, "lon": 75.7873},
    "bengaluru": {"lat": 12.9716, "lon": 77.5946},
    "chennai":   {"lat": 13.0827, "lon": 80.2707},
}

START_DATE = "2022-01-01"
END_DATE = "2025-12-31"
HOURLY_VARS = [
    "shortwave_radiation",
    "wind_speed_10m",
    "temperature_2m",
    "cloud_cover",
    "relative_humidity_2m",
    "precipitation",
]

def fetch_zone(name, lat, lon):
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat}&longitude={lon}"
        f"&start_date={START_DATE}&end_date={END_DATE}"
        f"&hourly={','.join(HOURLY_VARS)}"
        f"&timezone=Asia/Kolkata"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "AcademicResearchScript/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    h = pd.DataFrame(data["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    h["date"] = h["time"].dt.date
    h["hour"] = h["time"].dt.hour

    # Physical PV conversion (normalized capacity factor in [0, 1]) with cell temperature derating
    # Standard NOCT approx: T_cell = T_amb + (NOCT - 20)/800 * G, gamma = -0.004 / degC
    G = h["shortwave_radiation"].clip(lower=0.0)
    T_cell = h["temperature_2m"] + (25.0 / 800.0) * G
    pv_cf = (G / 1000.0) * (1.0 - 0.004 * (T_cell - 25.0)).clip(lower=0.5, upper=1.15)
    pv_cf = pv_cf.clip(lower=0.0, upper=1.0)

    # Physical wind turbine capacity factor curve (cut-in 3 m/s, rated 12 m/s, cut-out 25 m/s)
    # Open-Meteo wind_speed_10m is in km/h by default -> convert to m/s
    v = h["wind_speed_10m"].clip(lower=0.0) / 3.6
    wind_cf = np.where(
        v < 3.0, 0.0,
        np.where(v < 12.0, ((v - 3.0) / 9.0) ** 3,
                 np.where(v <= 25.0, 1.0, 0.0))
    )
    h["pv_cf"] = pv_cf
    h["wind_cf"] = wind_cf

    # Daytime peak hours (09:00-17:00) for peak solar/cooling dispatch window
    day = h[(h["hour"] >= 9) & (h["hour"] <= 17)]
    daily_all = h.groupby("date").agg(
        temp_mean=("temperature_2m", "mean"),
        temp_max=("temperature_2m", "max"),
        cloud_mean=("cloud_cover", "mean"),
        rh_mean=("relative_humidity_2m", "mean"),
        precip_sum=("precipitation", "sum"),
        wind_cf_mean=("wind_cf", "mean"),
        wind_ms_mean=("wind_speed_10m", lambda s: (s / 3.6).mean()),
    )
    daily_day = day.groupby("date").agg(
        pv_cf_peak=("pv_cf", "mean"),
        rad_peak=("shortwave_radiation", "mean"),
        cloud_peak=("cloud_cover", "mean"),
    )
    out = daily_all.join(daily_day)
    out.columns = [f"{name}_{c}" for c in out.columns]
    return out

def main():
    os.makedirs("data", exist_ok=True)
    dfs = []
    for name, coords in ZONES.items():
        print(f"Fetching ERA5 archive for {name} ({coords['lat']}, {coords['lon']})...")
        df_z = fetch_zone(name, coords["lat"], coords["lon"])
        dfs.append(df_z)
        time.sleep(1.0)
    full = pd.concat(dfs, axis=1).sort_index()
    full.index.name = "date"
    full = full.dropna()
    out_csv = os.path.join("data", "india_era5_daily_2022_2025.csv")
    full.to_csv(out_csv)
    sha = hashlib.sha256(open(out_csv, "rb").read()).hexdigest()
    meta = {
        "source": "Open-Meteo Historical Weather API (ERA5 Reanalysis, CC-BY 4.0)",
        "start_date": str(full.index.min()),
        "end_date": str(full.index.max()),
        "n_days": int(len(full)),
        "zones": ZONES,
        "columns": list(full.columns),
        "sha256": sha,
    }
    with open(os.path.join("data", "india_era5_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {len(full)} days x {full.shape[1]} columns to {out_csv} (SHA256: {sha[:16]}...)")

if __name__ == "__main__":
    main()
