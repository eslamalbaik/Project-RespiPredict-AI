# Kaggle notebook

`respipredict-ai-v3.ipynb` is the final pipeline (`experiments/positivity_rate/`) as one self-contained notebook.
With the two input files below it reproduces the numbers in `README.md` and in Chapter 6 of the report.

## Inputs (Kaggle dataset)

| File | Source in this repository |
|---|---|
| `saudi_influenza_who_2015_2026.csv` | `Data Set/Data Set/saudi_influenza_who_2015_2026.csv` |
| `saudi_weather_weekly.csv` | `Data Set/saudi_weather_weekly.csv` (has the `source` column: NOAA up to 2019-W21, Open-Meteo after) |

The weather file must be the repository version. An older single-source weather export (no `source` column) still runs,
but the notebook prints a warning and the weather rows (F3, including the 1-week Random Forest) can differ.

## Updating the Kaggle notebook

1. **Dataset:** open the dataset `respipredict-dataset` → *New Version* → upload the two files above (replace
   `saudi_weather_weekly.csv`) → *Create*.
2. **Notebook:** open the existing notebook → *Edit* → *File* → *Import Notebook* → choose `respipredict-ai-v3.ipynb`
   (this replaces the cells) → check that the dataset is attached under *Input* → *Save Version* → *Save & Run All*.

Run time on a 4-core Kaggle CPU: about 10 minutes with `FULL_SEARCH = False` (default), 15–20 minutes with
`FULL_SEARCH = True` (all 70 candidates per horizon). Section 5 explains why both give the same selection and test numbers.
