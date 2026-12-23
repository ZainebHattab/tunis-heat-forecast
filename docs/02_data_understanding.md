# 02 Data Understanding

## Data source (Open-Meteo Historical Weather API, reanalysis)

- Training data: Open-Meteo **Historical Weather API** (`archive-api.open-meteo.com/v1/archive`),
  hourly values, ECMWF IFS reanalysis (~9 km grid), 2017-01-01 to the latest available day.
- Live data (daily job): Open-Meteo **Forecast API** (`api.open-meteo.com/v1/forecast`) with
  `past_days`, because the archive lags a few days behind (decision D6, checked in DU-05).
- Every request uses `timezone=Africa/Tunis`, so a "day" is the local calendar day (D9).
- Code: `src/data/fetch.py` (`fetch_data(city, start, end)`), notebook `notebooks/01_pull_data.ipynb`.

## Variables and aggregation rules (local day, Africa/Tunis)

Hourly variables requested: `temperature_2m`, `relative_humidity_2m`, `wind_speed_10m`,
`surface_pressure`, `cloud_cover`, `precipitation`. They are aggregated to one row per local day:

| Column | Unit | Rule |
|---|---|---|
| date | - | local calendar day |
| city | - | city key (`tunis`) |
| tmax / tmin / tmean | °C | max / min / mean of `temperature_2m` |
| humidity_mean | % | mean of `relative_humidity_2m` |
| wind_max | km/h | max of `wind_speed_10m` (unit checked from `hourly_units`) |
| pressure_mean | hPa | mean of `surface_pressure` |
| cloud_mean | % | mean of `cloud_cover` |
| precip_sum | mm | sum of `precipitation` |
| n_hours | - | number of hourly rows in the day (24 expected; 23/25 on DST days if any) |
| source | - | `archive` or `forecast` |

Tunisia has no daylight-saving time at present, so every local day should have 24 hours.

## Coverage and period
*To fill after running `notebooks/01_pull_data.ipynb` (DU-01): first and last date, number of rows.*

## Data quality checks (missing values, n_hours, outliers)
Produced by `python -m src.eda` (DU-04): `reports/figures/quality_check.png` and
`reports/data_quality.csv` (missing values per column, duplicated dates, gaps in the
calendar, days with `n_hours != 24`, values outside physical ranges).

## Exploratory findings
*Five bullets to write after running `python -m src.eda` on the real data (DU-04).
Figures: `annual_cycle.png`, `yearly_trend.png`, `tmax_distribution.png`, `quality_check.png`.*

1. Annual cycle: ...
2. Trend over the years: ...
3. Tmax distribution and the 95th percentile: ...
4. Missing values / duplicates: ...
5. Outliers and extremes (e.g. summer 2023 heat wave): ...

## Train/serve gap (DU-05)
*To fill after running `notebooks/02_source_gap.ipynb`: table of mean absolute difference
per variable between archive and forecast data on the last ~30 days, plus the verdict for D6.*

## Limitations (reanalysis is not station data)

*Section DU-07, ready to paste in the report.*

The data used in this project does not come from a weather station. It comes from the Open-Meteo
Historical Weather API, which serves **reanalysis**: the output of a numerical weather model
(ECMWF IFS) that has been corrected with past observations and stored on a regular grid of about
9 km. Each value is the model's best estimate for a grid cell around Tunis, not a thermometer
reading at Tunis-Carthage airport. This has four consequences for our results.

First, **extremes are smoothed**. A grid cell averages over coast, city, lake and hills, so the
hottest afternoon peaks measured at a station are usually higher than the reanalysis value, and
very local events (urban heat island, sea breeze timing) are blurred. Our heat-alert threshold is
therefore a threshold on *reanalysis* Tmax; it should not be compared directly with official
INM (Institut National de la Météorologie) warnings.

Second, **the model has its own biases**. Reanalysis can be systematically too warm or too cold
for a given place and season. Our models learn the reanalysis climate, so they inherit these
biases; an error of 1 °C against our data is not an error of 1 °C against reality.

Third, **live inputs come from a different source**. The archive is only complete a few days
after the fact, so the daily job reads recent days from the Open-Meteo Forecast API. The two
sources are close but not identical; the size of this train/serve gap is measured in DU-05 and
is a real drift risk for the deployed model.

Fourth, **comparison with professional forecasts is not fair in our favour**. Open-Meteo's own
forecast comes from full physical models with far more information than our handful of local
features. Our goal is not to beat them but to build a reproducible pipeline that beats simple
baselines (persistence and climatology).
