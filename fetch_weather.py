# Weekly weather for Saudi Arabia, 2017-2026, from Open-Meteo.
# One source for the whole period so temperature, humidity and wind are measured the same way.
# Output: Data Set/saudi_weather_weekly.csv

import time
import pandas as pd
import requests

CITIES = {
    "Riyadh": (24.7136, 46.6753),
    "Jeddah": (21.4858, 39.1925),
    "Dammam": (26.4207, 50.0888),
    "Abha": (18.2164, 42.5053),
    "Tabuk": (28.3998, 36.5715),
    "Hail": (27.5114, 41.7208),
    "Najran": (17.4924, 44.1277),
    "Jazan": (16.8892, 42.5611),
}

START = "2017-01-02"
END = "2026-07-19"
OUT = "Data Set/saudi_weather_weekly.csv"
API = "https://archive-api.open-meteo.com/v1/archive"


def fetch_city(lat, lon):
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": START,
        "end_date": END,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m",
        "wind_speed_unit": "ms",
        "timezone": "auto",
    }
    r = requests.get(API, params=params, timeout=120)
    r.raise_for_status()
    h = r.json()["hourly"]
    return pd.DataFrame({
        "time": pd.to_datetime(h["time"]),
        "temperature_C": h["temperature_2m"],
        "humidity_pct": h["relative_humidity_2m"],
        "wind_speed_ms": h["wind_speed_10m"],
    })


frames = []
for city, (lat, lon) in CITIES.items():
    print(f"fetching {city}")
    df = fetch_city(lat, lon)
    df["city"] = city
    frames.append(df)
    time.sleep(1)

hourly = pd.concat(frames, ignore_index=True)
hourly = hourly.dropna()

iso = hourly["time"].dt.isocalendar()
hourly["ISO_YEAR"] = iso["year"]
hourly["ISO_WEEK"] = iso["week"]

# Average each city's week first, then average the cities, so a city with
# more readings does not pull the national mean toward itself.
per_city = hourly.groupby(["ISO_YEAR", "ISO_WEEK", "city"])[
    ["temperature_C", "humidity_pct", "wind_speed_ms"]
].mean().reset_index()

weekly = per_city.groupby(["ISO_YEAR", "ISO_WEEK"])[
    ["temperature_C", "humidity_pct", "wind_speed_ms"]
].mean().reset_index()

# Monday of each ISO week, so the dataset can join on a real date.
weekly["ISO_WEEKSTARTDATE"] = pd.to_datetime(
    weekly["ISO_YEAR"].astype(str) + "-" + weekly["ISO_WEEK"].astype(str) + "-1",
    format="%G-%V-%u",
)
weekly = weekly.sort_values("ISO_WEEKSTARTDATE").reset_index(drop=True)
weekly = weekly[["ISO_WEEKSTARTDATE", "ISO_YEAR", "ISO_WEEK",
                 "temperature_C", "humidity_pct", "wind_speed_ms"]]

assert not weekly.duplicated("ISO_WEEKSTARTDATE").any(), "duplicate weeks"
assert weekly.notna().all().all(), "missing values in output"

weekly.to_csv(OUT, index=False)
print(f"{len(weekly)} weeks, {weekly.ISO_WEEKSTARTDATE.min().date()} to {weekly.ISO_WEEKSTARTDATE.max().date()}")
print(f"saved {OUT}")
