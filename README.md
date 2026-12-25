# Aral Sea: node selection and joint state-input estimation against simple benchmarks

Code of the manuscript "Evaluation of Structure-Based Node Selection and Joint State-Input Estimation against Simple Benchmarks for Satellite Monitoring of the Aral Sea Region".

Run the scripts in `codes/` in the order of their numbers. All settings and the random seed (20261208) are in `config.py`. New results go to `outputs/<script name>/`. Tested with Python 3.13, numpy 2.5, pandas 2.2, scipy 1.16, rasterio 1.4 and matplotlib 3.10.

| Script | Purpose |
|---|---|
| `00_download_modis_et.py` | calendar-month ET totals from the dated composites on Google Earth Engine, list of the source composites |
| `01_prepare_data.py` | date-matched, NoData-masked pixel x month arrays, analysis domain, trace of one pixel |
| `02_node_selection.py` | network design, seven benchmark designs, sensitivity to the settings |
| `03_state_space.py` | adaptive state-space model, forecast benchmarks, scored pairs, tests of the flags |
| `04_joint_estimation.py` | augmented Kalman filter, observability, recovery of inputs, reconstruction of states |
| `07_et_definition.py` | sensitivity to the definition of monthly ET |
| `08_check_alignment.py` | check of the pixel index and time series against the files |
| `10_selection_stability.py` | network design after removing a few random pixels |

Switches (environment variables): `ARAL_DOMAIN=2012` builds the domain only from data up to December 2012. `ARAL_ET=median` uses the median composite sum x days / 8. `ARAL_OUT_DIR` sets the output folder (use a separate one for each sensitivity run; steps 03 and 04 with `ARAL_ET=median` need the outputs of steps 01, 02 and 07 in it) and `ARAL_RAW_DIR` the folder of the monthly MODIS files.

## Input files

ET, the recovered LST month and the list of composites are produced by `00_download_modis_et.py`, which needs your own Google Earth Engine account (`export GEE_PROJECT=<your project>`). The download of the other files is not part of this repository. The code expects these monthly GeoTIFF files (EPSG:4326, window 57.5-62.5 E, 42.5-48.0 N). The paths are set in `config.py`.

| Files | Content | NoData |
|---|---|---|
| `data/modis_raw/modis_ndvi_monthly/Aral_NDVI_YYYY_MM.tif` | MOD13Q1 NDVI, median of the composites that start in the month | 0 |
| `data/modis_raw/modis_lst_monthly/Aral_LST_YYYY_MM.tif` | MOD11A2 daytime and nighttime LST (degC), median as above | 0 |
| `data/modis_lst_recovered/LST_YYYY_MM.tif` | same as above for February 2019 | -9999 |
| `data/modis_et_calendar/ET_YYYY_MM.tif` | MOD16A2GF: calendar-month total (mm), days with valid data, median of the composite sums | -9999 |
| `data/modis_raw/modis_landcover_yearly/Aral_LandCover_YYYY.tif` | MCD12Q1 LC_Type1, 2001-2022 | - |
| `data/era5_land_monthly_aggr/ERA5L_YYYY_MM.tif` | ERA5-Land monthly precipitation and mean 2 m air temperature | - |

The calendar-month ET total divides each composite sum by its length in days, multiplies it by the number of days shared with the month and adds up the contributions. `results/09_check_valid_zeros/` holds the count of valid zeros in the source composites, which was made on Google Earth Engine.

## Data and results in this repository

- `data/selected_pixels_monthly.csv`: monthly NDVI, LST, ET, precipitation and air temperature of the 50 selected pixels, February 2000 to December 2024 (empty: no valid data)
- `data/modis_composites.csv`: start dates of the source composites behind every monthly value
- `data/`: calendar, monthly coverage, domain climate and traced pixels
- `results/<script name>/`: result tables of the paper. `results/06_paper_numbers/numbers.json` collects the numbers quoted in the paper. The scripts that draw the figures and format the tables are not included. The prefixes `domain2012_` and `et_median_` mark the two sensitivity runs.

The full monthly rasters are not included.

Sources: MODIS products MOD13Q1, MOD11A2, MOD16A2GF and MCD12Q1 (version 6.1) from NASA LP DAAC. The precipitation and temperature columns contain modified Copernicus Climate Change Service information (ERA5-Land). Neither the European Commission nor ECMWF is responsible for any use of this information.
