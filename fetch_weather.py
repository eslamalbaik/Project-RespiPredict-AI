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

start = "2017-01-02"
end = "2026-07-19"
url = "https://archive-api.open-meteo.com/v1/archive"


def get_city_weather(lat, lon):
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m",
        "wind_speed_unit": "ms",
        "timezone": "auto",
    }
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    data = r.json()["hourly"]
    return pd.DataFrame({
        "time": pd.to_datetime(data["time"]),
        "temperature_C": data["temperature_2m"],
        "humidity_pct": data["relative_humidity_2m"],
        "wind_speed_ms": data["wind_speed_10m"],
    })


all_cities = []
for city, (lat, lon) in cities.items():
    print("downloading", city)
    df = get_city_weather(lat, lon)
    df["city"] = city
    all_cities.append(df)
    time.sleep(1)

hourly = pd.concat(all_cities, ignore_index=True)
hourly = hourly.dropna()

iso = hourly["time"].dt.isocalendar()
hourly["year"] = iso["year"]
hourly["week"] = iso["week"]

cols = ["temperature_C", "humidity_pct", "wind_speed_ms"]

# average each city first, then average the cities together
city_weekly = hourly.groupby(["year", "week", "city"])[cols].mean().reset_index()
weekly = city_weekly.groupby(["year", "week"])[cols].mean().reset_index()

# monday of each week, used later to join with the flu data
weekly["ISO_WEEKSTARTDATE"] = pd.to_datetime(
    weekly["year"].astype(str) + "-" + weekly["week"].astype(str) + "-1",
    format="%G-%V-%u")

weekly = weekly.sort_values("ISO_WEEKSTARTDATE")
weekly = weekly[["ISO_WEEKSTARTDATE"] + cols]

weekly.to_csv("Data Set/saudi_weather_weekly.csv", index=False)
print(len(weekly), "weeks saved")
