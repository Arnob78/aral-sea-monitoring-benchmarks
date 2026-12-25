# Aral Sea: node selection and joint state-input estimation against simple benchmarks

Code of the manuscript "Evaluation of Structure-Based Node Selection and Joint State-Input Estimation against Simple Benchmarks for Satellite Monitoring of the Aral Sea Region".

Run `bash run_all.sh` in `codes/`. All settings and the random seed (20261208) are in `config.py`. New results go to `outputs/<script name>/`. Steps 00 and 09 need a Google Earth Engine account: `export GEE_PROJECT=<your project>`. Python packages: numpy, pandas, scipy, rasterio, matplotlib, earthengine-api, requests.

| Script | Purpose |
|---|---|
| `00_download_era5.py` | ERA5-Land monthly precipitation and 2 m air temperature |
| `00_download_modis.py` | monthly medians of MOD13Q1 NDVI, MOD11A2 LST and MOD16A2GF ET, annual MCD12Q1 land cover |
| `00_download_modis_et.py` | calendar-month ET totals, recovered LST month, list of the dated source composites (`data/modis_composites.csv`) |
| `01_prepare_data.py` | date-matched, NoData-masked pixel x month arrays, analysis domain, trace of one pixel |
| `02_node_selection.py` | network design, seven benchmark designs, sensitivity to the settings |
| `03_state_space.py` | adaptive state-space model, forecast benchmarks, scored pairs, tests of the flags |
| `04_joint_estimation.py` | augmented Kalman filter, observability, recovery of inputs, reconstruction of states |
| `05_paper_figures.py`, `06_paper_numbers.py` | figures, tables and every number quoted in the paper (`numbers.json`) |
| `07_et_definition.py` | sensitivity to the definition of monthly ET |
| `08_check_alignment.py` | check of the pixel index and time series against the files |
| `09_check_valid_zeros.py` | count of valid zeros stored as NoData |
| `10_selection_stability.py` | network design after removing a few random pixels |

Switches (environment variables): `ARAL_DOMAIN=2012` builds the domain only from data up to December 2012. `ARAL_ET=median` uses the median composite sum x days / 8. `ARAL_OUT_DIR` sets the output folder and `ARAL_RAW_DIR` the folder of the monthly MODIS files.

NoData: files of `00_download_modis_et.py` store NoData as -9999, so a valid zero stays valid. Files of `00_download_modis.py` store NoData as 0.

## Data and results in this repository

- `data/selected_pixels_monthly.csv`: monthly NDVI, LST, ET, precipitation and air temperature of the 50 selected pixels, February 2000 to December 2024 (empty: no valid data)
- `data/modis_composites.csv`: start dates of the source composites behind every monthly value
- `data/`: calendar, monthly coverage, domain climate and traced pixels
- `results/<script name>/`: result tables of the paper. The prefixes `domain2012_` and `et_median_` mark the two sensitivity runs.

The full monthly rasters are not included. The download scripts retrieve them from Google Earth Engine.

Sources: MODIS products MOD13Q1, MOD11A2, MOD16A2GF and MCD12Q1 (version 6.1) from NASA LP DAAC. The precipitation and temperature columns contain modified Copernicus Climate Change Service information (ERA5-Land). Neither the European Commission nor ECMWF is responsible for any use of this information.
