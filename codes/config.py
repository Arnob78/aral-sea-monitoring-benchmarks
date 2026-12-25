"""Shared configuration of the Aral Sea pipeline.

All paths, analysis period, random seeds and method settings live here so that every
script uses identical settings and every reported number can be traced to one file.
"""
import os

# ----------------------------------------------------------------------------- paths
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
REV_DIR = os.path.dirname(CODE_DIR)          # holds codes/, data/ and outputs/
OUT_DIR = os.environ.get("ARAL_OUT_DIR", os.path.join(REV_DIR, "outputs"))   # override only for reproducibility checks

# monthly MODIS files written by 00_download_modis.py; set ARAL_RAW_DIR to use another folder
_LOCAL_RAW = os.path.join(REV_DIR, "..", "..", "input_data", "14_ARAL_SEA_Data")
RAW_DIR = os.environ.get("ARAL_RAW_DIR", _LOCAL_RAW if os.path.isdir(_LOCAL_RAW) else os.path.join(REV_DIR, "data", "modis_raw"))
NDVI_DIR = os.path.join(RAW_DIR, "modis_ndvi_monthly")      # Aral_NDVI_YYYY_MM.tif, band 1 = NDVI (scaled 1e-4)
LST_DIR = os.path.join(RAW_DIR, "modis_lst_monthly")        # Aral_LST_YYYY_MM.tif, band 1 = LST_Day (degC), band 2 = LST_Night
ET_DIR = os.path.join(RAW_DIR, "modis_et_monthly")          # Aral_ET_YYYY_MM.tif, band 1 = ET (mm / 8 d), band 2 = PET
LC_DIR = os.path.join(RAW_DIR, "modis_landcover_yearly")    # Aral_LandCover_YYYY.tif, MCD12Q1 LC_Type1
ERA5_DIR = os.path.join(REV_DIR, "data", "era5_land_monthly_aggr")  # re-downloaded ERA5-Land MONTHLY_AGGR
ET_CAL_DIR = os.path.join(REV_DIR, "data", "modis_et_calendar")      # calendar-month ET totals
LST_REC_DIR = os.path.join(REV_DIR, "data", "modis_lst_recovered")   # LST month missing in the original exports
COMPOSITES_CSV = os.path.join(REV_DIR, "data", "modis_composites.csv")  # dated source composites per month

# ----------------------------------------------------------------------------- study area
BOUNDS = (57.5, 42.5, 62.5, 48.0)   # west, south, east, north (degrees, WGS84)
GEE_PROJECT = os.environ.get("GEE_PROJECT")   # your own Google Earth Engine project, needed by steps 00 and 09

# ----------------------------------------------------------------------------- period
# NDVI starts in February 2000 (MOD13Q1 has no January 2000 composite), so the common
# analysis period is February 2000 - December 2024 = 299 calendar months.
START = (2000, 2)
END = (2024, 12)

# ----------------------------------------------------------------------------- data handling
NODATA = 0.0                 # GEE GeoTIFF exports write masked pixels as 0
MIN_VALID_FRACTION = 0.80    # a pixel belongs to the domain if NDVI is valid in >= 80 % of months
WATER_CLASS = 17             # MCD12Q1 LC_Type1 water; pixels that are water in every year are excluded

# ----------------------------------------------------------------------------- reproducibility
SEED = 20261208

# ----------------------------------------------------------------------------- split
# Sensitivity switches; the defaults give the results of the paper.
#   ARAL_DOMAIN=2012      domain mask and land-cover strata built only from data up to December 2012
#   ARAL_ET=median        ET as median composite sum x days / 8 (definition of the first revision)
DOMAIN_MODE = os.environ.get("ARAL_DOMAIN", "full")
ET_DEFINITION = os.environ.get("ARAL_ET", "calendar")
FILL = -9999.0               # NoData of the files downloaded in revision 2 (a valid 0 stays valid)

TRAIN_END = (2012, 12)       # training / selection period: Feb 2000 - Dec 2012; test: Jan 2013 - Dec 2024


def out(step, *parts):
    """Output path helper: outputs/<step>/<parts...>, directory created on demand."""
    d = os.path.join(OUT_DIR, step)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, *parts)


def load_step(name):
    """Import a pipeline script by file name (names start with a digit, so `import` cannot be used),
    e.g. load_step("03_state_space")."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("step_" + name, os.path.join(CODE_DIR, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
