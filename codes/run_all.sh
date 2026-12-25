#!/usr/bin/env bash
# Run the pipeline end to end; logs go to ../outputs*/<step>.log
# Steps 00 and 09 need Google Earth Engine:  export GEE_PROJECT=<your project>
# Existing downloads are kept.
set -euo pipefail
cd "$(dirname "$0")"
run() {  # run <output folder> <step>
  mkdir -p "../$1"; echo "=== $2 -> $1"
  ARAL_OUT_DIR="$(cd "../$1" && pwd)" python3 -W ignore "$2.py" 2>&1 | tee "../$1/$2.log"
}
for s in 00_download_era5 00_download_modis 00_download_modis_et 01_prepare_data 02_node_selection 03_state_space \
         04_joint_estimation 07_et_definition 08_check_alignment 09_check_valid_zeros 10_selection_stability; do
  run outputs "$s"
done
# selection repeated on the domain defined with data up to December 2012
export ARAL_DOMAIN=2012
run outputs_domain2012 01_prepare_data
run outputs_domain2012 02_node_selection
unset ARAL_DOMAIN
# models repeated with ET as median composite sum x days / 8
mkdir -p ../outputs_et_median
for d in 01_prepare_data 02_node_selection 07_et_definition; do ln -sfn "../outputs/$d" "../outputs_et_median/$d"; done
export ARAL_ET=median
run outputs_et_median 03_state_space
run outputs_et_median 04_joint_estimation
unset ARAL_ET
run outputs 05_paper_figures
run outputs 06_paper_numbers
