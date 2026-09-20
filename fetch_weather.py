# Downloads hourly weather for 8 Saudi cities and saves the weekly averages.
# Output: Data Set/saudi_weather_weekly.csv

import time
import pandas as pd
import requests

cities = {
    "Riyadh": (24.7136, 46.6753),
    "Jeddah": (21.4858, 39.1925),
    "Dammam": (26.4207, 50.0888),
    "Abha": (18.2164, 42.5053),
    "Tabuk": (28.3998, 36.5715),
    "Hail": (27.5114, 41.7208),
    "Najran": (17.4924, 44.1277),
    "Jazan": (16.8892, 42.5611),
}

url = "https://archive-api.open-meteo.com/v1/archive"

data = []
for city, (lat, lon) in cities.items():
    print("downloading", city)
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": "2017-01-02",
        "end_date": "2026-07-19",
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m",
        "wind_speed_unit": "ms",
        "timezone": "auto",
    }
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame({
        "time": pd.to_datetime(h["time"]),
        "temperature_C": h["temperature_2m"],
        "humidity_pct": h["relative_humidity_2m"],
        "wind_speed_ms": h["wind_speed_10m"],
    })
    df["city"] = city
    data.append(df)
    time.sleep(1)

hourly = pd.concat(data, ignore_index=True).dropna()

iso = hourly["time"].dt.isocalendar()
hourly["year"] = iso["year"]
hourly["week"] = iso["week"]

cols = ["temperature_C", "humidity_pct", "wind_speed_ms"]

# average each city first so a city with more readings doesn't pull the mean
by_city = hourly.groupby(["year", "week", "city"])[cols].mean().reset_index()
weekly = by_city.groupby(["year", "week"])[cols].mean().reset_index()

# monday of each week, to join with the flu data later
weekly["ISO_WEEKSTARTDATE"] = pd.to_datetime(
    weekly["year"].astype(str) + "-" + weekly["week"].astype(str) + "-1",
    format="%G-%V-%u")

weekly = weekly.sort_values("ISO_WEEKSTARTDATE")
weekly[["ISO_WEEKSTARTDATE"] + cols].to_csv("Data Set/saudi_weather_weekly.csv", index=False)
print(len(weekly), "weeks saved")
