# BiDim-Plant phenotyping code

## 1. What the script does

`code/main.py` computes the nine bidimensional phenotypes of the paper from the binary
foreground masks of the BiDim-Plant dataset:

| Group | Phenotypes |
|---|---|
| Temporal–perspective (BTP) | GTP (growth trajectory pattern), SRI (structural reorientation index), DSSI (directional stress sensitivity index) |
| Temporal–modality (BTM) | SFCI (structure–function coordination), MDI (modality divergence), CMSI (cross-modality switching) |
| Modality–perspective (BMP) | DFAI (directional functional asymmetry), DCI (directional compensation), VFSI (vertical function stratification) |

For each plant it reads the Vis, Fluo and IR masks of the four side views at every timepoint,
cleans them (opening + closing, 11 × 11 px elliptical kernel), converts pixel counts to the scale of
the first imaging date, and computes the phenotypes per plant and modality pair. It then compares
control and drought plants (Welch t-test, Benjamini–Hochberg FDR) and runs the IR zoom sensitivity
analysis for millet and sunflower.

All thresholds given in the Methods are constants at the top of `main.py`, each labelled with
its section of the paper. Examples are the SFCI 1 % threshold, the 11 px kernel, the DCI 0.5 SD
weak-view rule and SRI R_min = 0.02.

## 2. How to run

```
pip install -r requirements.txt
python code/main.py                  # all four species
python code/main.py Millet Sunflower # selected species only
```

The masks are read from `BIDIM_DATA_DIR`. If that variable is not set, the script uses the folder
that contains this folder. To use another location:

```
BIDIM_DATA_DIR=/path/to/BiDim-Plant python code/main.py            # Linux / macOS
set BIDIM_DATA_DIR=D:\BiDim-Plant & python code\main.py             # Windows cmd
```

On Windows, also set `PYTHONIOENCODING=utf-8` when redirecting the console output to a file.
Running all four species takes about 10–15 minutes on a desktop PC.

## 3. Input data

**Masks.** Download the dataset from Zenodo:[ _DOI to be filled in_](https://zenodo.org/records/24213809)
(`BiDim-Plant_Buckwheat.zip`, `_Sunflower.zip`, `_GreenBasil.zip`, `_Millet.zip`). Unzip all four
archives into one folder. The script expects this layout:

```
<BIDIM_DATA_DIR>/
  <Species>-<C|D>-<n>-Groundtruth/<Modality>_SV_<angle>/<YYYY-MM-DD>_<time>_<id>.png
  BiDim-Plant_code/            (this folder, if the default BIDIM_DATA_DIR is used)
```

- `Species`: Buckwheat, Sunflower, GreenBasil, Millet.
- `C` / `D`: control or drought; `n`: replicate 1–3.
- `Modality`: Vis, Fluo or IR; `angle`: 0, 72, 144 or 216.
- A pixel counts as plant if its grey level is above 127.
- Only the `-Groundtruth` mask folders are read. The raw images in the same archives are not
  needed to run the script.

**Included inputs** (`inputs/`):

| File | Content |
|---|---|
| `scale_table.csv` | pixel-scale factor s per species, date and modality (Vis, Fluo; IR has s = 1). Areas are divided by s². |
| `pot_reference_functional.csv` | pot-template scale per Fluo / IR image. It gives the IR zoom date of millet and sunflower. |

## 4. Output

The script creates `results/` next to `code/`. Every table ends with the columns `pipeline`,
`code_sha256`, `run_date`, `scale_table_sha256`, `s_coeffs` and `scenario`, so each table can be
traced to the code version and scale table that produced it.

| File | Content |
|---|---|
| `all_summary_data.csv` | one row per plant (`Species`, `Plant`, `Group`): all phenotypes, sensitivity variants, counts and flags |
| `column_roles.csv` | role of each column of `all_summary_data.csv`: main, sensitivity, diagnostic or identifier |
| `group_statistics_per_species.csv` | control vs drought per species and main phenotype; see the columns listed below the table |
| `group_statistics_pooled.csv` | the same comparison with all species pooled |
| `group_statistics_sensitivity_per_species.csv` | the same comparison for the sensitivity variants (separate FDR family) |
| `dssi_species.csv` | `DSSI_weak` and `DSSI_var` per species, with bootstrap 95 % CI, RD per view, and 100 / 75 / 50 % windows |
| `dssi_fits.csv`, `dssi_fit_params.csv` | linear fit per plant × view: fitted values, residuals, slope, intercept, RMSE, R² |
| `sfci_cmsi_intervals.csv` | label of every interval: up, down, stable, onset, no detection or missing (SFCI); dominant, tie or invalid (CMSI) |
| `bmp_timepoints.csv` | DFAI, DCI, DCI consistency and VFSI per plant × modality × timepoint, with the number of usable views |
| `bmp_valid_counts.csv`, `bmp_weighting_comparison.csv` | valid timepoints per group; equal-session vs time-weighted BMP means |
| `biomass_timeseries.csv`, `com_trajectory.csv` | scale-normalized area and centroid per plant × modality × view × timepoint |
| `gtp_disp.csv`, `gtp_disp_descriptive.csv`, `gtp_descriptive.csv` | GTP components per view: tortuosity, net displacement, sideways fraction (descriptive) |
| `dci_defined.csv` | whether DCI is defined at the last timepoint |
| `ir_zoom_sensitivity.csv`, `ir_zoom_sensitivity_plants.csv` | millet and sunflower IR phenotypes under three scenarios: main, before the IR zoom date, and s_IR = Fluo zoom factor |
| `run_manifest.json` | code version, all parameters, s per species and date, IR zoom dates |

Columns of the `group_statistics_*.csv` tables: `Species`, `Metric`, `N_Control`, `Mean_Control`,
`Std_Control`, `N_Drought`, `Mean_Drought`, `Std_Drought`, `t_stat`, `p_value`, `sig_p<0.05`,
`p_value_fdr` and `sig_fdr<0.05`.

Main phenotype columns of `all_summary_data.csv` (role `main` in `column_roles.csv`):

| Column | Phenotype |
|---|---|
| `GTP`, `SRI` | growth trajectory pattern; structural reorientation index (Vis) |
| `SFCI_Vis_Fluo_%`, `SFCI_Vis_IR_%` | share of active intervals in which both modalities change in the same direction (%) |
| `MDI_Vis_Fluo`, `MDI_Vis_IR` | time-averaged difference of the max-normalized area curves |
| `CMSI_Vis_Fluo`, `CMSI_Vis_IR` | switches of the dominant modality per eligible interval pair |
| `DFAI_<M>_avg` | directional functional asymmetry, mean over defined timepoints (M = Fluo, IR) |
| `DCI_<M>_avg`, `DCI_cons_<M>_avg` | DCI (%) in structurally weak views and its consistency (share above expectation) |
| `VFSI_mean_<M>_avg`, `VFSI_range_<M>_avg` | vertical stratification, mean and range over the four views |

With three plants per group, p-values are exploratory.

## License and citation

License: see `LICENSE`. Please cite: _paper reference / DOI_.
