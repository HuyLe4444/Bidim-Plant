"""
INTEGRATED PLANT PHENOTYPING v2: COM + SYNC + DFAI + SRI + DSSI + DCI + VFSI + MDI + CMSI
=========================================================================================
Copy of fin_simp.py with the zero-baseline / missing-data rules and the extra outputs
requested in review (#339, #341, #345, #347, #451, #453, #456, #458, #460, #461, #464,
#466, #467). Phenotype definitions are unchanged unless stated below.

Conventions (all modalities)
- An area series has two kinds of empty value:
    missing: no observation          -> NaN (never turned into 0)
    zero:    observed, but empty mask -> 0
- Every phenotype also writes its counts (n_valid, n_skipped, ...) to the per-plant tables.
- Every output file carries the pipeline version (code hash, run date, scale coefficients s).

Changes from fin_simp.py
- SFCI (#456, #458): each interval (t-1, t) of each modality is up / down / stable
  (area(t-1) > 0, 1 % threshold), detection_onset (0 -> > 0), no_detection (0 -> 0) or
  missing. SFCI (main) is unchanged: coordinated share of the intervals in which both
  modalities are up or down. Added counts, sensitivity A (one stable + one changing counts
  as disagreement) and sensitivity B (functional onset counts as an increase).
- CMSI (#461): a relative growth rate exists only when area(t-1) > 0. An interval is
  dominant (Vis / functional), tie (both rates valid, |difference| < delta) or invalid
  (onset, no_detection, missing). Ties and invalid intervals are skipped when pairing
  consecutive dominant intervals. CMSI = switches / eligible pairs; NaN with < 1 pair.
- DFAI (#466): NaN with all_zero_detection = True when every functional area at a timepoint
  is 0; time means use only defined timepoints. Old policy (DFAI = 0) kept as sensitivity.
- DFAI / DCI read areas from biomass_data instead of counting mask pixels. Their per-view
  ratios are compared within one timepoint, where s is common to all views, so the values
  equal the old ones; the IR scale scenario can then reuse them.
- BMP time means (#464): equal-session mean over defined timepoints (main) and a
  time-weighted mean that integrates only over intervals whose two endpoints are defined.
- DCI (manuscript v12, Eq. 31-33): DCI (%) = 100 (mean over weak views of N_M / N^_M - 1),
  N^_M = N_Vis x mean FR_M; DCI_cons = share of weak views above expectation. Undefined
  when no view is weak or a mask is empty at any view. Replaces the old share-of-weak-views
  DCI and the permutation-based DCI_excess.
- GTP (manuscript v12): sideways fraction SF = |sum dx| / L_net and L_net in plant widths
  (L_net / median scale-normalized width) per view; reported with GTP, not tested.
- MDI (#460): unchanged; uses only timepoints where both areas are observed.
- IR zoom sensitivity (#341), Millet and Sunflower: stable window and s_IR scenario.
- SRI (#347, #451): SRI_day, number of valid pairs, R_min in {0.01, 0.02, 0.05}.
- DSSI (#453): fits / residuals, window length, 50 % / 75 % windows, bootstrap counts.
- GTP_disp (#345, optional, descriptive only): SD of Vis tortuosity across valid views.
- Tested family (group_statistics_*) = the phenotypes of the paper only: GTP, SRI,
  SFCI, MDI, CMSI and the BMP time means (DFAI, DCI, DCI_cons, VFSI_mean, VFSI_range),
  per functional modality. TPR, path lengths, Mismatch_% and the single-timepoint BMP
  values (*_snapshot) are diagnostic; SRI_day and the other variants are sensitivity
  columns with their own FDR family. DSSI is species-level (dssi_species.csv).
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from typing import List, Dict, Tuple, Optional
from scipy import stats
import re, gc, json, hashlib, datetime

PIPELINE_NAME = 'fin_v2'

# Functional modalities (everything except Vis structural)
FUNCTIONAL_MODALITIES = ['Fluo', 'IR']

# Image file names: '2019-07-03_17-37-18.072_141700.png' or 'plant_2019-07-03_...png'
DATE_FILE_RE = re.compile(r'^(?:plant_)?(\d{4}-\d{2}-\d{2})_')

# ==============================================================================
# PARAMETERS (as stated in Methods; section numbers refer to the paper)
# ==============================================================================
# Preprocessing (3.2.3)
MASK_THRESHOLD = 127          # mask pixel = plant if grey level > this (masks are 0/255)
KERNEL = 11                   # elliptical structuring element, KERNEL x KERNEL px; opening then
                              # closing. Module-level so sensitivity_v2.py can vary it (5-21 px)
IR_ZOOM_SCALE_THRESHOLD = 0.9 # IR zoom date = first date whose median IR pot-template scale < this

# GTP (3.1.1.1)
TPR_MIN_DX_FRAC = 0.01        # |dx| below this fraction of the median plant width is ignored
TPR_ANGLE_DEG = 30.0          # soft (< angle) vs hard turning point
MIN_NET_FRAC = 0.01           # tortuosity undefined if net displacement < 1 % of median width

# SRI (3.1.1.2)
SRI_R_MIN = 0.02              # orientation undefined if resultant length R <= this
SRI_R_MIN_GRID = (0.01, 0.02, 0.05)   # sensitivity values of R_min

# DSSI (3.1.1.3)
DSSI_MIN_FRAC = 0.05          # RD undefined if control slope < this x max control slope
DSSI_N_BOOT = 2000            # bootstrap replicates (plants resampled within group)
DSSI_SEED = 0                 # random seed of the bootstrap
DSSI_WINDOWS = (1.0, 0.75, 0.5)       # fraction of the imaging period used (100 / 75 / 50 %)

# SFCI (3.1.2.1)
SFCI_PCT_THRESHOLD = 1.0      # min % change per interval to count as up / down (else stable)

# CMSI (3.1.2.3)
CMSI_DELTA_PER_DAY = 0.025    # tie if |difference of relative growth rates| < this per day
                              # (= 0.05 per interval / median 2-day sampling interval)

# DCI (3.1.3.2)
DCI_WEAK_SD = 0.5             # view is structurally weak if N_Vis < mean - DCI_WEAK_SD x SD
                              # (population SD over the four views)

# VFSI (3.1.3.3)
VFSI_MIN_ROWS = 3             # VFSI undefined for a view whose mask is < 3 rows high

# Statistics
ALPHA = 0.05                  # significance level (nominal p and Benjamini-Hochberg FDR)

# Tunable phenotype parameters (defaults); analyze_plant_phenotypes(params=...) overrides.
DEFAULT_PARAMS = {
    'sfci_pct_threshold': SFCI_PCT_THRESHOLD,
    'cmsi_delta_per_day': CMSI_DELTA_PER_DAY,
    'tpr_min_dx_frac':    TPR_MIN_DX_FRAC,
    'tpr_angle_deg':      TPR_ANGLE_DEG,
    'min_net_frac':       MIN_NET_FRAC,
    'sri_r_min':          SRI_R_MIN,
    'sri_r_min_grid':     SRI_R_MIN_GRID,
    'dssi_min_frac':      DSSI_MIN_FRAC,
    'dssi_n_boot':        DSSI_N_BOOT,
    'dssi_windows':       DSSI_WINDOWS,
}


_trapz = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')   # numpy >= 2 removed trapz


def _nanmean(values) -> float:
    """Mean ignoring NaN; NaN when nothing is defined (no RuntimeWarning)."""
    arr = np.asarray(values, dtype=float)
    return float(np.mean(arr[np.isfinite(arr)])) if np.isfinite(arr).any() else np.nan


def parse_days(dates: List[str]) -> np.ndarray:
    """Days since the first date (float). Raises if any date fails to parse."""
    d = pd.to_datetime(pd.Series(list(dates)), format='%Y-%m-%d', errors='coerce')
    assert not d.isna().any(), f"unparseable dates: {[x for x, bad in zip(dates, d.isna()) if bad]}"
    return ((d - d.iloc[0]).dt.total_seconds() / 86400).to_numpy()


# ==============================================================================
# PIPELINE VERSION (#339): stamped into every output file
# ==============================================================================

RUN_INFO: Dict[str, str] = {}


def _file_sha256(path: str, n: int = 12) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:n]


def init_run_info(scale_table: Optional[str] = None) -> Dict[str, str]:
    """Code hash, run date and scale table identity of this run (filled once per run)."""
    RUN_INFO.clear()
    RUN_INFO.update(
        pipeline=PIPELINE_NAME,
        code_sha256=_file_sha256(os.path.abspath(__file__)),
        run_date=datetime.datetime.now().isoformat(timespec='seconds'),
        scale_table=os.path.basename(scale_table) if scale_table else 'none',
        scale_table_sha256=_file_sha256(scale_table) if scale_table else 'none',
    )
    return RUN_INFO


def s_coeff_string(scales_plant: Optional[Dict[str, np.ndarray]]) -> str:
    """Distinct consecutive s values per modality, e.g. 'Vis=1|1.3627;Fluo=1|0.7826|0.4771;IR=1'."""
    if scales_plant is None:
        return 'raw_pixels'
    parts = []
    for m, s in scales_plant.items():
        vals = []
        for x in np.asarray(s, dtype=float):
            r = round(float(x), 4)
            if not vals or vals[-1] != r:
                vals.append(r)
        parts.append(f"{m}=" + '|'.join(f'{v:g}' for v in vals))
    return ';'.join(parts)


def stamp(df: pd.DataFrame, s_coeffs, scenario: str = 'main') -> pd.DataFrame:
    """Append the run version columns. s_coeffs: one string, or {species: string} mapped
    through the 'Species' column. 'scenario' and 's_coeffs' are added only if absent."""
    out = df.copy()
    if 'scenario' not in out.columns:
        out['scenario'] = scenario
    if 's_coeffs' in out.columns:
        pass                                   # set per row by the caller
    elif isinstance(s_coeffs, dict):
        out['s_coeffs'] = out['Species'].map(s_coeffs) if 'Species' in out.columns \
            else ' || '.join(f'{k}: {v}' for k, v in s_coeffs.items())
    else:
        out['s_coeffs'] = s_coeffs
    for k, v in RUN_INFO.items():
        out[k] = v
    return out


# ==============================================================================
# IMAGE LOADING & ALIGNMENT
# ==============================================================================

def load_multiview_images(data_dir: str, plant_names: List[str],
                         modalities: List[str] = ['Vis', 'Fluo', 'IR'],
                         views: List[str] = ['SV_0', 'SV_72', 'SV_144', 'SV_216'],
                         skip: int = 0) -> Dict:
    """Load images from multiple modalities and views.

    Only files named '<YYYY-MM-DD>_...png' or 'plant_<YYYY-MM-DD>_...png' are
    loaded (IR masks carry the 'plant_' prefix; 'bgblk_'/'gauss_' variants that
    sit in some IR folders are skipped). Raises if the date lists differ between
    any two modality/view series of the same plant, because every downstream
    function pairs timepoints by index.
    """
    all_images = {}

    for plant_name in plant_names:
        plant_data = {}
        dates_ref = None
        ref_key = None

        for modality in modalities:
            modality_data = {}

            for view in views:
                view_path = os.path.join(data_dir, plant_name, f"{modality}_{view}")
                if not os.path.exists(view_path):
                    continue

                image_files, skipped = [], []
                for f in sorted(os.listdir(view_path)):
                    if not f.endswith('.png'):
                        continue
                    m = DATE_FILE_RE.match(f)
                    if m:
                        image_files.append((m.group(1), f))
                    else:
                        skipped.append(f)
                if skipped:
                    print(f"      [load] {plant_name}/{modality}_{view}: skipped {len(skipped)} "
                          f"non-plant files (e.g. {skipped[0]})")
                image_files.sort()
                if skip > 0:
                    image_files = image_files[skip:]

                images = []
                dates = []

                for date, img_file in image_files:
                    img = cv2.imread(os.path.join(view_path, img_file), cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        raise IOError(f"cannot read {os.path.join(view_path, img_file)}")
                    images.append((img > MASK_THRESHOLD).astype(np.uint8))
                    dates.append(date)

                modality_data[view] = images
                if dates_ref is None:
                    dates_ref, ref_key = dates, f"{modality}_{view}"
                else:
                    assert dates == dates_ref, (
                        f"{plant_name}: dates of {modality}_{view} ({len(dates)}) differ from "
                        f"{ref_key} ({len(dates_ref)}): "
                        f"only here {sorted(set(dates) - set(dates_ref))}, "
                        f"only in ref {sorted(set(dates_ref) - set(dates))}")

            plant_data[modality] = modality_data

        plant_data['dates'] = dates_ref
        all_images[plant_name] = plant_data
    
    return all_images


def save_processed_images(all_images: Dict, output_dir: str = 'result_image'):
    """Save all processed binary images to disk"""
    os.makedirs(output_dir, exist_ok=True)
    
    for plant_name, plant_data in all_images.items():
        plant_dir = os.path.join(output_dir, plant_name)
        os.makedirs(plant_dir, exist_ok=True)
        
        for modality, modality_data in plant_data.items():
            if modality == 'dates':
                continue
                
            for view, images in modality_data.items():
                view_dir = os.path.join(plant_dir, f"{modality}_{view}")
                os.makedirs(view_dir, exist_ok=True)
                
                for i, img in enumerate(images):
                    date = plant_data['dates'][i] if i < len(plant_data['dates']) else f"img_{i:03d}"
                    filename = f"{date}_{modality}_{view}.png"
                    cv2.imwrite(os.path.join(view_dir, filename), img * 255)


def remove_noise(mask: np.ndarray, kernel_size: Optional[int] = None) -> np.ndarray:
    """Clean binary mask using morphological operations (kernel_size None -> KERNEL)"""
    kernel_size = KERNEL if kernel_size is None else kernel_size
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    return cleaned


def frame_geometry(clean: np.ndarray) -> Optional[Dict]:
    """Centroid and extent of a cleaned mask in its ORIGINAL camera frame (before cropping).
    The frame size (H, W) identifies the camera setting."""
    ys, xs = np.nonzero(clean)
    if xs.size == 0:
        return None
    return dict(x_com=xs.mean(), y_com=ys.mean(), x_min=xs.min(), x_max=xs.max(),
                H=clean.shape[0], W=clean.shape[1])


def load_scale_table(path: str, species: str, dates: List[str],
                     modalities: List[str]) -> Dict[str, np.ndarray]:
    """Per-timepoint length scale s (pixels per unit length relative to the species'
    first date) for each modality, from scale_table.py output. IR has no estimate
    (Vis/IR ratio too noisy) and is assumed constant: s = 1.
    Lengths/coordinates are divided by s, areas by s**2."""
    table = pd.read_csv(path)
    table = table[table.species == species].set_index('date')
    if table.empty:
        raise ValueError(f"no scale table rows for species '{species}' in {path}")
    missing = [d for d in dates if d not in table.index]
    if missing:
        raise ValueError(f"scale table for {species} lacks dates {missing}")
    cols = {'Vis': 's_vis', 'Fluo': 's_fluo'}
    return {m: (table.loc[dates, cols[m]].to_numpy(float) if m in cols else np.ones(len(dates)))
            for m in modalities}


def get_bbox(mask: np.ndarray) -> Optional[Tuple]:
    """Get bounding box of binary mask"""
    coords = np.where(mask > 0)
    if len(coords[0]) == 0:
        return None
    return (np.min(coords[0]), np.max(coords[0]), np.min(coords[1]), np.max(coords[1]))


def crop_to_mask(clean: np.ndarray) -> np.ndarray:
    """Crop a cleaned mask to its bounding box (1x1 empty mask if there is no foreground).
    Translation does not change any phenotype that uses areas or row extents."""
    bbox = get_bbox(clean)
    if bbox is None:
        return np.zeros((1, 1), dtype=np.uint8)
    y0, y1, x0, x1 = bbox
    return clean[y0:y1 + 1, x0:x1 + 1]


def prepare_masks(all_images: Dict, modalities: List[str], views: List[str]):
    """Clean every mask (opening + closing, KERNEL) and crop it to its bounding box.

    Returns (masks, geometry). geometry[plant][modality][view] = [frame_geometry(...) per
    timepoint], measured on the cleaned mask in its original frame, because cropping
    discards the frame position. Plants are processed one at a time and their raw
    images are freed, to bound memory on the 6576x4384 frames."""
    masks, geometry = {}, {}
    for plant_name in list(all_images.keys()):
        plant_data = all_images.pop(plant_name)
        masks_plant, geometry_plant = {}, {}
        for modality in modalities:
            if modality not in plant_data:
                continue
            masks_modality, geometry_modality = {}, {}
            for view in views:
                if view not in plant_data[modality]:
                    continue
                cleaned = [remove_noise(img) for img in plant_data[modality][view]]
                geometry_modality[view] = [frame_geometry(c) for c in cleaned]
                masks_modality[view] = [crop_to_mask(c) for c in cleaned]
                plant_data[modality][view] = None      # free raw images
            masks_plant[modality] = masks_modality
            geometry_plant[modality] = geometry_modality
        masks_plant['dates'] = plant_data['dates']
        masks[plant_name] = masks_plant
        geometry[plant_name] = geometry_plant
        del plant_data
        gc.collect()
    return masks, geometry


# ==============================================================================
# BIOMASS EXTRACTION
# ==============================================================================

def extract_biomass_multimodal(masks: Dict, modalities: List[str], views: List[str],
                               scales: Optional[Dict] = None) -> Dict:
    """Extract biomass from all modalities and views.
    scales[plant][modality]: per-timepoint length scale s; areas are divided by s**2
    (pixel area at the species' first-date scale). None keeps raw pixel counts."""
    biomass_data = {}

    for plant_name, plant_data in masks.items():
        biomass_plant = {}

        for modality in modalities:
            if modality not in plant_data:
                continue

            biomass_modality = {}
            for view in views:
                if view not in plant_data[modality]:
                    continue
                area = np.array([np.sum(img > 0) for img in plant_data[modality][view]], dtype=float)
                if scales is not None:
                    area = area / scales[plant_name][modality][:len(area)] ** 2
                biomass_modality[view] = area
            
            biomass_plant[modality] = biomass_modality
        
        biomass_plant['dates'] = plant_data['dates']
        biomass_data[plant_name] = biomass_plant
    
    return biomass_data


# ==============================================================================
# CENTER OF MASS TRACKING (Vis only, per BTP spec)
# ==============================================================================

def calculate_center_of_mass(mask: np.ndarray) -> Tuple[float, float]:
    """Calculate center of mass (centroid) of binary mask"""
    if np.sum(mask) == 0:
        return (0, 0)
    
    y_coords, x_coords = np.where(mask > 0)
    y_com = np.mean(y_coords)
    x_com = np.mean(x_coords)
    
    return (y_com, x_com)


def com_coordinates(geom: Optional[Dict], s: float) -> Tuple[float, float]:
    """Centroid of one frame in the camera frame, divided by the length scale s
    (x to the right, y upwards). The frame origin is fixed within one camera setting, so
    differences between timepoints of the same setting measure centroid movement. Values
    taken under different camera settings (different frame size) are not comparable;
    the step across a setting change is excluded in track_center_of_mass."""
    if geom is None:
        return (np.nan, np.nan)
    return (geom['x_com'] / s, (geom['H'] - geom['y_com']) / s)


def track_center_of_mass(masks: Dict, modalities: List[str], views: List[str],
                         geometry: Dict, scales: Optional[Dict] = None,
                         tpr_min_dx_frac: float = DEFAULT_PARAMS['tpr_min_dx_frac'],
                         tpr_angle_deg: float = DEFAULT_PARAMS['tpr_angle_deg'],
                         min_net_frac: float = DEFAULT_PARAMS['min_net_frac']) -> Dict:
    """Track the centroid trajectory (see com_coordinates) of each modality and view.
    geometry comes from prepare_masks; scales[plant][modality] supplies s per timepoint
    (1 if None)."""
    com_results = {}

    for plant_name, plant_data in masks.items():
        plant_com = {}

        for modality in modalities:
            if modality not in plant_data:
                continue

            modality_com = {}

            for view in views:
                if view not in plant_data[modality]:
                    continue

                images = plant_data[modality][view]
                n_timepoints = len(images)

                s_t = (scales[plant_name][modality] if scales is not None
                       else np.ones(n_timepoints))
                geoms = geometry[plant_name][modality][view]
                com_trajectory = np.array([com_coordinates(g, s_t[t]) for t, g in enumerate(geoms)],
                                          dtype=float)

                # Steps that cannot be measured: the step between two timepoints with
                # different frame sizes (camera-setting change) or a missing mask.
                sizes = [(g['H'], g['W']) if g is not None else None for g in geoms]
                step_valid = np.array([sizes[t] is not None and sizes[t + 1] is not None
                                       and sizes[t] == sizes[t + 1]
                                       for t in range(n_timepoints - 1)], dtype=bool)
                widths = np.array([(g['x_max'] - g['x_min'] + 1) / s_t[t] if g is not None else np.nan
                                   for t, g in enumerate(geoms)])
                median_width = float(np.nanmedian(widths)) if np.isfinite(widths).any() else np.nan

                velocities = np.full((max(n_timepoints - 1, 0), 3), np.nan)
                for t in range(n_timepoints - 1):
                    if not step_valid[t]:
                        continue
                    dx = com_trajectory[t+1, 0] - com_trajectory[t, 0]
                    dy = com_trajectory[t+1, 1] - com_trajectory[t, 1]
                    velocities[t] = (dx, dy, np.hypot(dx, dy))
                ok = np.isfinite(velocities[:, 2]) if len(velocities) else np.zeros(0, bool)

                # A5 — turning points: sign changes of dx between consecutive
                # *decisive* steps (|dx| >= MIN_DX); the angle is measured between
                # the two vectors that define the sign change (both non-zero).
                # A step that cannot be measured resets the comparison.
                MIN_DX = tpr_min_dx_frac * median_width if np.isfinite(median_width) else 0.0
                turning_points = soft_turning_points = hard_turning_points = 0
                prev_vec = None
                for t in range(len(velocities)):
                    if not ok[t]:
                        prev_vec = None
                        continue
                    dx, dy = velocities[t, 0], velocities[t, 1]
                    if abs(dx) < MIN_DX or dx == 0:
                        continue
                    if prev_vec is not None and np.sign(dx) != np.sign(prev_vec[0]):
                        turning_points += 1
                        cosang = np.dot(prev_vec, [dx, dy]) / (np.linalg.norm(prev_vec) * np.hypot(dx, dy))
                        angle = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
                        if angle < tpr_angle_deg:
                            soft_turning_points += 1
                        else:
                            hard_turning_points += 1
                    prev_vec = np.array([dx, dy])
                n_elig = max(1, int(ok.sum()) - 1)           # = T-2 when every step is valid
                normalized_turning_points = turning_points / n_elig
                normalized_soft_turning_points = soft_turning_points / n_elig
                normalized_hard_turning_points = hard_turning_points / n_elig

                # A6 — displacement / tortuosity over valid steps only.
                # net = |sum of valid step vectors| (= end - start when all are valid),
                # so tortuosity = sum|v| / |sum v| >= 1 by the triangle inequality.
                total_displacement = float(np.sum(velocities[ok, 2])) if ok.any() else np.nan
                net_displacement = (float(np.hypot(*velocities[ok, :2].sum(axis=0)))
                                    if ok.any() else np.nan)
                MIN_NET = min_net_frac * median_width if np.isfinite(median_width) else 0.0
                tortuosity = (total_displacement / net_displacement
                              if ok.any() and net_displacement >= MIN_NET and net_displacement > 0
                              else np.nan)
                # Sideways fraction (Eq. 9): |sum of valid dx| / L_net, defined with tortuosity.
                sideways_fraction = (float(abs(velocities[ok, 0].sum()) / net_displacement)
                                     if np.isfinite(tortuosity) else np.nan)
                # Displacements in plant widths (divided by the median width w_k)
                net_widths = (net_displacement / median_width
                              if np.isfinite(median_width) and median_width > 0 else np.nan)
                total_widths = (total_displacement / median_width
                                if np.isfinite(median_width) and median_width > 0 else np.nan)
                mean_velocity = float(np.mean(velocities[ok, 2])) if ok.any() else np.nan
                # A3 — per-day speed (intervals between snapshots are 1-8 days)
                days = parse_days(plant_data['dates'][:n_timepoints])
                dt = np.diff(days)
                mean_speed_per_day = (float(np.sum(velocities[ok, 2]) / np.sum(dt[ok]))
                                      if ok.any() else np.nan)

                modality_com[view] = {
                    'COM_trajectory': com_trajectory,
                    'velocities': velocities,
                    'step_valid': step_valid,
                    'median_width': median_width,
                    'total_displacement': total_displacement,
                    'net_displacement': net_displacement,
                    'tortuosity': tortuosity,
                    'sideways_fraction': sideways_fraction,
                    'net_displacement_widths': net_widths,
                    'total_displacement_widths': total_widths,
                    'mean_velocity': mean_velocity,
                    'mean_speed_per_day': mean_speed_per_day,
                    'turning_points': turning_points,
                    'normalized_turning_points': normalized_turning_points,
                    'soft_turning_points': soft_turning_points,
                    'hard_turning_points': hard_turning_points,
                    'normalized_soft_turning_points': normalized_soft_turning_points,
                    'normalized_hard_turning_points': normalized_hard_turning_points
                }
            
            plant_com[modality] = modality_com
        
        plant_com['dates'] = plant_data['dates']
        com_results[plant_name] = plant_com
    
    return com_results


def plot_com_trajectories(com_results: Dict, modalities: List[str], views: List[str], species: str = ""):
    """Plot COM trajectories comparing Control vs Drought plants"""
    
    control_plants = [p for p in com_results.keys() if '-C-' in p]
    drought_plants = [p for p in com_results.keys() if '-D-' in p]
    
    if not control_plants or not drought_plants:
        print("Need both Control and Drought plants for comparison")
        return
    
    control_plant = control_plants[0]
    drought_plant = drought_plants[0]
    
    n_rows = 2
    n_views = len(views)
    
    fig, axes = plt.subplots(n_rows, n_views, figsize=(6*n_views, 5*n_rows))
    fig.suptitle(f'Center of Mass Trajectories: {species} (Vis only)', fontsize=16, fontweight='bold')
    
    if n_views == 1:
        axes = axes.reshape(-1, 1)
    
    cmap = LinearSegmentedColormap.from_list('time', 
                                             ['blue', 'cyan', 'yellow', 'orange', 'red'])
    
    plant_types = [('Control', control_plant, 0), ('Drought', drought_plant, 1)]
    
    for plant_type_name, plant_name, row_idx in plant_types:
        plant_data = com_results[plant_name]
        
        for view_idx, view in enumerate(views):
            ax = axes[row_idx, view_idx]
            
            modality = 'Vis'
            if modality not in plant_data or view not in plant_data[modality]:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center', fontsize=12)
                ax.set_title(f'{plant_type_name} - {view}', fontsize=12, fontweight='bold')
                continue
            
            trajectory = plant_data[modality][view]['COM_trajectory']
            n_points = len(trajectory)
            
            if n_points == 0:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center', fontsize=12)
                ax.set_title(f'{plant_type_name} - {view}', fontsize=12, fontweight='bold')
                continue
            
            colors = cmap(np.linspace(0, 1, n_points))
            
            for t in range(n_points):
                ax.plot(trajectory[t, 0], trajectory[t, 1], 'o', 
                       color=colors[t], markersize=8, 
                       markeredgecolor='black', markeredgewidth=1,
                       zorder=3)
                
                if t == 0:
                    ax.text(trajectory[t, 0], trajectory[t, 1] + 20, 'START', 
                           ha='center', fontsize=9, fontweight='bold',
                           bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
                elif t == n_points - 1:
                    ax.text(trajectory[t, 0], trajectory[t, 1] - 20, 'END', 
                           ha='center', fontsize=9, fontweight='bold',
                           bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
            
            for t in range(n_points - 1):
                arrow = FancyArrowPatch(
                    (trajectory[t, 0], trajectory[t, 1]),
                    (trajectory[t+1, 0], trajectory[t+1, 1]),
                    arrowstyle='->', mutation_scale=15, 
                    linewidth=2, color=colors[t], alpha=0.6,
                    zorder=2
                )
                ax.add_patch(arrow)
            
            ax.invert_yaxis()
            
            x_range = trajectory[:, 0].max() - trajectory[:, 0].min()
            y_range = trajectory[:, 1].max() - trajectory[:, 1].min()
            x_padding = x_range * 0.1 if x_range > 0 else 50
            y_padding = y_range * 0.1 if y_range > 0 else 50
            
            ax.set_xlim(trajectory[:, 0].min() - x_padding, 
                       trajectory[:, 0].max() + x_padding)
            ax.set_ylim(trajectory[:, 1].max() + y_padding,
                       trajectory[:, 1].min() - y_padding)
            
            ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
            ax.set_xlabel('X Position (pixels)', fontsize=10)
            ax.set_ylabel('Y Position (pixels)', fontsize=10)
            ax.set_title(f'{plant_type_name} - {view}', fontsize=12, fontweight='bold')
            
            metrics = plant_data[modality][view]
            textstr = f"Total: {metrics['total_displacement']:.1f} px\n"
            textstr += f"Net: {metrics['net_displacement']:.1f} px\n"
            textstr += f"Tort: {metrics['tortuosity']:.2f}\n"
            textstr += f"Vel: {metrics['mean_velocity']:.2f} px/day\n"
            textstr += f"Turns: {metrics['turning_points']}\n"
            textstr += f"Norm Turns: {metrics['normalized_turning_points']:.3f}\n"
            textstr += f"Soft (<30°): {metrics['soft_turning_points']} | Hard (≥30°): {metrics['hard_turning_points']}"
            
            props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
            ax.text(0.05, 0.95, textstr, transform=ax.transAxes, 
                   fontsize=9, verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    
    output_dir = 'result_image'
    os.makedirs(output_dir, exist_ok=True)
    
    plt.savefig(os.path.join(output_dir, f'com_trajectories_{species.lower()}.png'), dpi=300, bbox_inches='tight')
    plt.close()


# ==============================================================================
# SYNC SCORE / SFCI — computed per functional modality (Fluo, IR) vs Vis
# SV_0 only, per BTM spec
# ==============================================================================

SFCI_CHANGING = ('up', 'down')
SFCI_DEFINED = ('up', 'down', 'stable')


def classify_interval(prev: float, curr: float,
                      pct_threshold: float = DEFAULT_PARAMS['sfci_pct_threshold']) -> Tuple[str, float]:
    """Label of one interval (t-1, t) of one area series, and its % change
    (NaN unless area(t-1) > 0):
        missing          either area not observed (NaN)
        up/down/stable   area(t-1) > 0, % change above / below / within +-pct_threshold
        detection_onset  area(t-1) = 0 and area(t) > 0
        no_detection     area(t-1) = 0 and area(t) = 0
    """
    if not (np.isfinite(prev) and np.isfinite(curr)):
        return 'missing', np.nan
    if prev > 0:
        pct = (curr - prev) / prev * 100
        if pct > pct_threshold:
            return 'up', pct
        if pct < -pct_threshold:
            return 'down', pct
        return 'stable', pct
    return ('detection_onset' if curr > 0 else 'no_detection'), np.nan


def sfci_from_labels(lab_vis: List[str], lab_func: List[str]) -> Dict:
    """SFCI (main), sensitivities A and B, and interval counts from per-interval labels.
    main: coordinated / intervals where both are up or down
    A:    coordinated / intervals where both are up, down or stable and at least one
          changes (one stable + one changing = disagreement)
    B:    as main, with a functional detection_onset counted as 'up'
    """
    pairs = list(zip(lab_vis, lab_func))
    n_total = len(pairs)

    def coordinated(ps):
        return sum(a == b for a, b in ps)

    active = [(a, b) for a, b in pairs if a in SFCI_CHANGING and b in SFCI_CHANGING]
    both_up = sum(a == b == 'up' for a, b in active)
    both_down = sum(a == b == 'down' for a, b in active)
    mismatch = len(active) - both_up - both_down

    a_set = [(a, b) for a, b in pairs if a in SFCI_DEFINED and b in SFCI_DEFINED
             and (a in SFCI_CHANGING or b in SFCI_CHANGING)]
    b_pairs = [(a, 'up' if b == 'detection_onset' else b) for a, b in pairs]
    b_active = [(a, b) for a, b in b_pairs if a in SFCI_CHANGING and b in SFCI_CHANGING]

    pct = lambda num, den: num / den * 100 if den > 0 else np.nan
    n_onset_vis = sum(a == 'detection_onset' for a, _ in pairs)
    n_onset_func = sum(b == 'detection_onset' for _, b in pairs)
    return {
        'n_days': n_total,
        'both_up': both_up,
        'both_down': both_down,
        'mismatch': mismatch,
        'sync_percent': pct(both_up + both_down, len(active)),
        'mismatch_percent': pct(mismatch, len(active)),
        'sync_percent_A': pct(coordinated(a_set), len(a_set)),
        'n_intervals_A': len(a_set),
        'sync_percent_B': pct(coordinated(b_active), len(b_active)),
        'n_active_intervals_B': len(b_active),
        'n_total_intervals': n_total,
        'n_onset_intervals': sum('detection_onset' in p for p in pairs),
        'n_onset_vis': n_onset_vis,
        'n_onset_func': n_onset_func,
        'n_no_detection_intervals': sum('no_detection' in p for p in pairs),
        'n_missing_intervals': sum('missing' in p for p in pairs),
        'n_active_intervals': len(active),
        'active_coverage': len(active) / n_total if n_total else np.nan,
        'n_one_stable_one_changing': sum((a == 'stable' and b in SFCI_CHANGING) or
                                         (b == 'stable' and a in SFCI_CHANGING) for a, b in pairs),
        'n_both_stable': sum(a == b == 'stable' for a, b in pairs),
    }


def calculate_sync_score_for_modality(biomass_data: Dict, functional_modality: str,
                                       reference_view: str = 'SV_0',
                                       pct_threshold: float = DEFAULT_PARAMS['sfci_pct_threshold']) -> Dict:
    """
    Calculate SFCI between Vis and one functional modality (Fluo or IR).
    Called separately for each functional modality.

    pct_threshold: minimum change between consecutive timepoints, as a PERCENTAGE of
    the previous area, required to classify an interval as "up" or "down" (otherwise
    stable). A percentage threshold makes this comparable across plant sizes.
    Intervals starting from a zero area are detection_onset / no_detection, not
    stable (see classify_interval); they never enter the main SFCI.
    """
    sync_results = {}

    for plant_name, plant_data in biomass_data.items():
        if 'Vis' not in plant_data or functional_modality not in plant_data:
            sync_results[plant_name] = {'error': f'Missing Vis or {functional_modality}'}
            continue
        if reference_view not in plant_data['Vis'] or reference_view not in plant_data[functional_modality]:
            sync_results[plant_name] = {'error': f'Missing {reference_view}'}
            continue

        vis_biomass = np.asarray(plant_data['Vis'][reference_view], dtype=float)
        func_biomass = np.asarray(plant_data[functional_modality][reference_view], dtype=float)
        n_timepoints = min(len(vis_biomass), len(func_biomass))

        lab_vis, lab_func, slope_vis, slope_func = [], [], [], []
        for t in range(1, n_timepoints):
            for bio, labs, slopes in [(vis_biomass, lab_vis, slope_vis),
                                      (func_biomass, lab_func, slope_func)]:
                label, pct_change = classify_interval(bio[t-1], bio[t], pct_threshold)
                labs.append(label)
                slopes.append(pct_change)

        res = sfci_from_labels(lab_vis, lab_func)
        to_dir = lambda labs: np.array([{'up': 1, 'down': -1}.get(l, 0) for l in labs])
        sync_results[plant_name] = {
            'functional_modality': functional_modality,
            'reference_view': reference_view,
            **res,
            'stress_warning': bool(res['mismatch_percent'] > 30),   # False when undefined (NaN)
            'labels_vis': lab_vis,
            'labels_func': lab_func,
            'direction_vis': to_dir(lab_vis),
            'direction_func': to_dir(lab_func),
            'slope_vis': np.array(slope_vis),
            'slope_func': np.array(slope_func),
        }

    return sync_results


def calculate_sync_score(biomass_data: Dict, modalities: List[str],
                         reference_view: str = 'SV_0',
                         pct_threshold: float = DEFAULT_PARAMS['sfci_pct_threshold']) -> Dict:
    """
    Compute SFCI for all functional modalities vs Vis.
    Returns nested dict: results[plant][modality] = sync_data
    """
    all_sync = {}
    for func_mod in FUNCTIONAL_MODALITIES:
        if func_mod not in modalities:
            continue
        per_mod = calculate_sync_score_for_modality(biomass_data, func_mod, reference_view, pct_threshold)
        for plant_name, data in per_mod.items():
            all_sync.setdefault(plant_name, {})[func_mod] = data
    return all_sync


def plot_sync_analysis(sync_results: Dict, biomass_data: Dict, modalities: List[str]):
    """Plot synchronization analysis for each plant and each functional modality"""
    
    for plant_name, mod_results in sync_results.items():
        for func_mod, sync_data in mod_results.items():
            if 'error' in sync_data:
                print(f"Skipping {plant_name} {func_mod}: {sync_data['error']}")
                continue
            
            fig, axes = plt.subplots(3, 1, figsize=(14, 12))
            fig.suptitle(f'Sync Score (SFCI) — Vis vs {func_mod}: {plant_name}', fontsize=16, fontweight='bold')
            
            dates = biomass_data[plant_name]['dates'][1:]
            n_days = sync_data['n_days']
            
            stage_divisions = [0, n_days//3, 2*n_days//3, n_days]
            stage_colors = ['lightblue', 'lightgreen', 'lightcoral']
            stage_labels = ['Early Growth', 'Mature', 'Late/Senescent']
            
            ax1 = axes[0]
            for i, (start, end, color) in enumerate(zip(stage_divisions[:-1], stage_divisions[1:], stage_colors)):
                ax1.axvspan(start, end, alpha=0.2, color=color)
            ax1.plot(range(n_days), sync_data['direction_vis'],  'o-', label='Vis',     markersize=6, linewidth=2)
            ax1.plot(range(n_days), sync_data['direction_func'], 's-', label=func_mod,  markersize=6, linewidth=2)
            ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax1.set_ylabel('Direction')
            ax1.set_yticks([-1, 0, 1])
            ax1.set_yticklabels(['Down', 'Stable', 'Up'])
            ax1.legend(loc='upper right')
            ax1.grid(True, alpha=0.3)
            ax1.set_title('Day-to-Day Growth Direction', fontsize=12, fontweight='bold')
            
            ax2 = axes[1]
            for start, end, color in zip(stage_divisions[:-1], stage_divisions[1:], stage_colors):
                ax2.axvspan(start, end, alpha=0.2, color=color)
            ax2.plot(range(n_days), sync_data['slope_vis'],  'o-', label='Vis',    markersize=5, linewidth=1.5)
            ax2.plot(range(n_days), sync_data['slope_func'], 's-', label=func_mod, markersize=5, linewidth=1.5)
            ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax2.set_ylabel('% Change from Previous Day')
            ax2.legend(loc='upper right')
            ax2.grid(True, alpha=0.3)
            ax2.set_title('Growth Rate (% Change)', fontsize=12, fontweight='bold')
            
            ax3 = axes[2]
            categories = ['Both Up', 'Both Down', 'Mismatch']
            values = [sync_data['both_up'], sync_data['both_down'], sync_data['mismatch']]
            colors_bar = ['green', 'blue', 'red']
            bars = ax3.bar(categories, values, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.5)
            for bar, val in zip(bars, values):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height,
                        f'{val}\n({val/n_days*100:.1f}%)',
                        ha='center', va='bottom', fontsize=11, fontweight='bold')
            ax3.set_ylabel('Number of Days')
            ax3.set_title('Synchronization Summary', fontsize=12, fontweight='bold')
            ax3.grid(True, alpha=0.3, axis='y')
            if sync_data['stress_warning']:
                ax3.text(0.5, 0.95, f"⚠️ STRESS WARNING: {sync_data['mismatch_percent']:.1f}% Decoupling",
                        transform=ax3.transAxes, fontsize=12, fontweight='bold', color='red',
                        ha='center', va='top', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))
            
            plt.tight_layout()
            output_dir = 'result_image'
            os.makedirs(output_dir, exist_ok=True)
            plt.savefig(os.path.join(output_dir, f'sync_analysis_{plant_name}_{func_mod}.png'), dpi=300, bbox_inches='tight')
            plt.close()


def print_sync_summary(sync_results: Dict):
    """Print sync score summary"""
    print("\n" + "="*80)
    print("SYNC SCORE / SFCI ANALYSIS")
    print("="*80)
    
    for plant_name, mod_results in sync_results.items():
        print(f"\n{plant_name}:")
        for func_mod, sync_data in mod_results.items():
            if 'error' in sync_data:
                print(f"  Vis vs {func_mod}: {sync_data['error']}")
                continue
            print(f"  Vis vs {func_mod} (View: {sync_data['reference_view']}):")
            print(f"    Days: {sync_data['n_days']} | Both Up: {sync_data['both_up']} | Both Down: {sync_data['both_down']} | Mismatch: {sync_data['mismatch']}")
            print(f"    Sync Score: {sync_data['sync_percent']:.1f}% | {'⚠️  STRESS WARNING' if sync_data['stress_warning'] else '✓  Normal'}")


# ==============================================================================
# SRI - STRUCTURAL REORIENTATION INDEX (Vis only — unchanged)
# ==============================================================================

def calculate_SRI(biomass_data: Dict, views: List[str],
                  r_min: float = DEFAULT_PARAMS['sri_r_min']) -> Dict:
    """
    Weighted-angle SRI from biomass across views.
    High SRI = strong reorientation over time; Low SRI = stable structure.

    Orientation at each timepoint: mean resultant of the view unit vectors weighted
    by the biomass share, minus the resultant of equal weights (mu_eq). The 4 side
    views (0, 72, 144, 216 deg) do not cover the circle evenly, so equal biomass in
    every view would otherwise give a spurious direction (108 deg); after
    subtracting mu_eq it gives R = 0.
    theta_w is undefined (NaN) when R <= r_min or when the plant has no biomass.
    SRI = mean angular change over consecutive timepoints where both angles are
    defined; SRI_per_day divides each change by its interval in days.
    """
    results = {}
    view_angles_deg = {}
    for v in views:
        try:
            view_angles_deg[v] = int(v.split('_')[1])
        except Exception:
            view_angles_deg[v] = 0

    for plant_name, plant_data in biomass_data.items():
        if 'Vis' not in plant_data:
            results[plant_name] = {'SRI': np.nan, 'error': 'Missing Vis modality'}
            continue

        available_views = [v for v in views if v in plant_data['Vis']]
        if not available_views:
            results[plant_name] = {'SRI': np.nan, 'error': 'No views available'}
            continue

        n_t = len(plant_data['Vis'][available_views[0]])
        angles_rad = np.array([np.radians(view_angles_deg[v]) for v in available_views])
        unit = np.stack([np.cos(angles_rad), np.sin(angles_rad)], 1)
        mu_eq = unit.mean(0)
        weighted_angles, resultant_R, dominant_views = [], [], []

        for t in range(n_t):
            biomasses = np.array([
                float(plant_data['Vis'][v][t]) if t < len(plant_data['Vis'][v]) else 0.0
                for v in available_views
            ])
            total = biomasses.sum()
            if total < 1e-9:
                weighted_angles.append(np.nan)
                resultant_R.append(np.nan)
                dominant_views.append(None)
                continue

            weights = biomasses / total
            mu = weights @ unit - mu_eq
            R = float(np.hypot(*mu))
            theta_w = float(np.degrees(np.arctan2(mu[1], mu[0])) % 360) if R > r_min else np.nan
            weighted_angles.append(theta_w)
            resultant_R.append(R)
            dominant_views.append(available_views[int(np.argmax(biomasses))])

        weighted_angles = np.array(weighted_angles, dtype=float)
        raw_diff = np.abs(np.diff(weighted_angles))
        angular_changes = np.minimum(raw_diff, 360 - raw_diff)          # NaN where either angle undefined
        dt = np.diff(parse_days(plant_data['dates'][:n_t]))
        valid = np.isfinite(angular_changes)
        sri_value = float(np.mean(angular_changes[valid])) if valid.any() else np.nan
        sri_per_day = float(np.mean(angular_changes[valid] / dt[valid])) if valid.any() else np.nan

        results[plant_name] = {
            'SRI': sri_value,
            'SRI_per_day': sri_per_day,
            'frac_undefined_timepoints': float(np.mean(~np.isfinite(weighted_angles))),
            'n_valid_changes': int(valid.sum()),
            'weighted_angles': weighted_angles,
            'resultant_R': np.array(resultant_R, dtype=float),
            'angular_changes': angular_changes,
            'dominant_views': dominant_views,
            'view_angle_map': view_angles_deg
        }

    return results


def plot_SRI_analysis(sri_results: Dict, biomass_data: Dict, species: str = ""):
    """Plot SRI analysis (weighted angle + angular change)"""
    for plant_name, data in sri_results.items():
        if 'error' in data:
            continue

        angles = data['weighted_angles']
        changes = data['angular_changes']
        sri_value = data['SRI']

        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        fig.suptitle(f'SRI - Structural Reorientation Index: {plant_name} ({species})', fontsize=16, fontweight='bold')

        ax1 = axes[0]
        ax1.plot(range(len(angles)), angles, marker='o', linewidth=2)
        ax1.set_title('Weighted Structural Orientation Over Time', fontsize=13, fontweight='bold')
        ax1.set_ylabel('Angle (degrees)')
        ax1.set_xlabel('Timepoint')
        ax1.set_ylim(0, 360)
        ax1.set_yticks([0, 72, 144, 216, 288, 360])
        ax1.grid(True, alpha=0.3)

        ax2 = axes[1]
        if len(changes) > 0:
            ax2.bar(range(1, len(angles)), changes, alpha=0.85)
        ax2.axhline(sri_value, linestyle='--', linewidth=2, label=f'SRI = {sri_value:.2f}°/step')
        ax2.set_title('Reorientation Magnitude Between Consecutive Timepoints', fontsize=13, fontweight='bold')
        ax2.set_ylabel('Angular Change (degrees)')
        ax2.set_xlabel('Step')
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        plt.tight_layout()
        output_dir = 'result_image'
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, f'sri_analysis_{plant_name}_{species.lower()}.png'), dpi=300, bbox_inches='tight')
        plt.close()


def print_SRI_summary(sri_results: Dict):
    """Print SRI summary"""
    print("\n" + "="*80)
    print("SRI - STRUCTURAL REORIENTATION INDEX")
    print("="*80)
    for plant_name, data in sri_results.items():
        if 'error' in data:
            print(f"{plant_name}: {data['error']}")
            continue
        print(f"{plant_name}: SRI = {data['SRI']:.2f} deg/step ({data['SRI_per_day']:.2f} deg/day), "
              f"undefined timepoints = {data['frac_undefined_timepoints']:.0%}")


# ==============================================================================
# DSSI - DIRECTIONAL STRESS SENSITIVITY INDEX (Vis only)
# ==============================================================================

def _extract_species_and_rep(plant_name: str):
    """
    Parse 'Buckwheat-C-2-Groundtruth' -> (species='Buckwheat', group='C', rep='2')
    Returns (None, None, None) if the name doesn't match the expected pattern.
    """
    m = re.match(r'^(.+)-([CD])-(\d+)-', plant_name)
    if not m:
        return None, None, None
    return m.group(1), m.group(2), m.group(3)


def _dssi_from_slopes(slopes: Dict[str, Dict[str, float]], ctrl: List[str], drt: List[str],
                     views: List[str], min_frac: float) -> Dict:
    """Group-mean slopes per view -> RD per view -> DSSI_weak / DSSI_var."""
    S_C = {v: float(np.mean([slopes[p][v] for p in ctrl])) for v in views}
    S_D = {v: float(np.mean([slopes[p][v] for p in drt])) for v in views}
    max_sc = max(S_C.values())
    RD = {v: ((S_D[v] - S_C[v]) / S_C[v]
              if max_sc > 0 and S_C[v] > min_frac * max_sc else np.nan) for v in views}
    rd = np.array(list(RD.values()), dtype=float)
    defined = np.isfinite(rd)
    return {
        'S_C': S_C, 'S_D': S_D, 'RD': RD,
        'DSSI_weak': float(np.nanmin(rd)) if defined.any() else np.nan,
        'DSSI_var':  float(np.nanvar(rd)) if defined.any() else np.nan,
        'most_sensitive_view': (min((v for v in views if np.isfinite(RD[v])), key=RD.get)
                                if defined.any() else None),
    }


def calculate_DSSI(biomass_data: Dict, views: List[str],
                   min_frac: float = DEFAULT_PARAMS['dssi_min_frac'],
                   n_boot: int = DEFAULT_PARAMS['dssi_n_boot'], seed: int = DSSI_SEED,
                   window_frac: float = 1.0) -> Dict:
    """
    DSSI per species from group-mean growth slopes (the definition in the paper):
      1. per plant and view: slope of Vis biomass vs time in days
         (units: px area at the species' first-date scale per day)
      2. S_C(view), S_D(view): mean slope over the replicates of each group
      3. RD(view) = (S_D - S_C) / S_C, only where S_C > min_frac * max_view S_C (else NaN)
      4. DSSI_weak = nanmin RD, DSSI_var = nanvar RD
    95% CI: bootstrap resampling the plants of each group with replacement.
    One value per species (not per plant).
    window_frac: only timepoints with day <= window_frac x (last day) enter the fit
    (1.0 = whole series; 0.75 / 0.5 for #453). Missing (NaN) areas are left out of the fit.
    Returns: results[species] = {DSSI_weak, DSSI_var, *_ci_low/high, RD_per_view, fits, ...}
    fits[plant][view] = {days, area, fitted, residual, slope, intercept, rmse, r2, n_points}
    """
    rng = np.random.default_rng(seed)
    groups = {}
    for name in biomass_data:
        spp, group, rep = _extract_species_and_rep(name)
        if spp is not None:
            groups.setdefault(spp, {}).setdefault(group, []).append(name)

    results = {}
    for spp, g in groups.items():
        ctrl, drt = sorted(g.get('C', [])), sorted(g.get('D', []))
        if not ctrl or not drt:
            results[spp] = {'error': f'Missing Control or Drought plants for {spp}'}
            continue
        use_views = [v for v in views
                     if all(v in biomass_data[p].get('Vis', {}) for p in ctrl + drt)]
        if not use_views:
            results[spp] = {'error': 'No views shared by all plants'}
            continue

        slopes, fits, window = {}, {}, {}
        for p in ctrl + drt:
            days = parse_days(biomass_data[p]['dates'])
            in_window = days <= window_frac * days[-1] + 1e-9
            window[p] = (int(in_window.sum()), float(days[in_window][-1]), float(days[-1]))
            slopes[p], fits[p] = {}, {}
            for v in use_views:
                y = np.asarray(biomass_data[p]['Vis'][v], dtype=float)
                d = days[:len(y)]
                keep = in_window[:len(y)] & np.isfinite(y)
                if keep.sum() < 2:
                    slopes[p][v] = np.nan
                    continue
                slope, intercept = np.polyfit(d[keep], y[keep], 1)
                fitted = slope * d[keep] + intercept
                resid = y[keep] - fitted
                ss_tot = float(np.sum((y[keep] - y[keep].mean()) ** 2))
                slopes[p][v] = float(slope)
                fits[p][v] = {'days': d[keep], 'area': y[keep], 'fitted': fitted, 'residual': resid,
                              'slope': float(slope), 'intercept': float(intercept),
                              'rmse': float(np.sqrt(np.mean(resid ** 2))),
                              'r2': float(1 - np.sum(resid ** 2) / ss_tot) if ss_tot > 0 else np.nan,
                              'n_points': int(keep.sum())}

        est = _dssi_from_slopes(slopes, ctrl, drt, use_views, min_frac)
        boot = np.full((n_boot, 2), np.nan)
        for b in range(n_boot):
            bc = list(rng.choice(ctrl, size=len(ctrl), replace=True))
            bd = list(rng.choice(drt, size=len(drt), replace=True))
            r = _dssi_from_slopes(slopes, bc, bd, use_views, min_frac)
            boot[b] = (r['DSSI_weak'], r['DSSI_var'])

        def ci(col):
            x = boot[:, col]
            x = x[np.isfinite(x)]
            return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (np.nan, np.nan)

        weak_lo, weak_hi = ci(0)
        var_lo, var_hi = ci(1)
        n_pts, win_days, full_days = window[ctrl[0]]
        results[spp] = {
            'species': spp,
            'window_frac': float(window_frac),
            'window_n_timepoints': n_pts,
            'window_days': win_days,
            'full_span_days': full_days,
            'DSSI_weak': est['DSSI_weak'],
            'DSSI_weak_ci_low': weak_lo, 'DSSI_weak_ci_high': weak_hi,
            'DSSI_var': est['DSSI_var'],
            'DSSI_var_ci_low': var_lo, 'DSSI_var_ci_high': var_hi,
            'most_sensitive_view': est['most_sensitive_view'],
            'RD_per_view': {v: {'RD': est['RD'][v], 'slope_control': est['S_C'][v],
                                'slope_drought': est['S_D'][v]} for v in use_views},
            'n_views_defined': int(sum(np.isfinite(est['RD'][v]) for v in use_views)),
            'slopes_per_plant': slopes,
            'fits': fits,
            'control_plants': ctrl, 'drought_plants': drt,
            'n_boot': n_boot,
            'n_boot_defined': int(np.isfinite(boot[:, 0]).sum()),
            'n_boot_var_defined': int(np.isfinite(boot[:, 1]).sum()),
        }

    return results


def plot_DSSI_analysis(dssi_results: Dict, views: List[str], species: str = ""):
    """Plot DSSI analysis (group-mean slopes + RD per view), one figure per species"""
    for spp, res in dssi_results.items():
        if 'error' in res:
            continue
        if species and spp != species:
            continue

        rd_data = res['RD_per_view']
        view_list = list(rd_data.keys())
        slope_ctrl = [rd_data[v]['slope_control'] for v in view_list]
        slope_drt  = [rd_data[v]['slope_drought'] for v in view_list]
        rd_vals    = [rd_data[v]['RD'] for v in view_list]
        most_sensitive = res['most_sensitive_view']

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(f'DSSI - Directional Stress Sensitivity: {spp} '
                     f'(DSSI_weak={res["DSSI_weak"]:.3f}, 95% CI {res["DSSI_weak_ci_low"]:.3f}..'
                     f'{res["DSSI_weak_ci_high"]:.3f})', fontsize=14, fontweight='bold')

        ax1 = axes[0]
        x = np.arange(len(view_list))
        ax1.bar(x - 0.2, slope_ctrl, width=0.4, label='Control (mean slope)', alpha=0.85)
        ax1.bar(x + 0.2, slope_drt, width=0.4, label='Drought (mean slope)', alpha=0.85)
        ax1.axhline(0, linestyle='--', linewidth=1.5)
        ax1.set_xticks(x)
        ax1.set_xticklabels([v.replace('SV_', '') + '°' for v in view_list])
        ax1.set_title('Group-mean Growth Slope by View', fontsize=13, fontweight='bold')
        ax1.set_ylabel('Slope (px area / day)')
        ax1.legend()
        ax1.grid(True, axis='y', alpha=0.3)

        ax2 = axes[1]
        bar_colors = ['crimson' if v == most_sensitive else 'steelblue' for v in view_list]
        ax2.bar(x, rd_vals, color=bar_colors, alpha=0.85, edgecolor='black')
        ax2.axhline(0, linestyle='--', linewidth=1.5)
        ax2.set_xticks(x)
        ax2.set_xticklabels([v.replace('SV_', '') + '°' for v in view_list])
        ax2.set_title('Relative Stress Effect RD(θ)', fontsize=13, fontweight='bold')
        ax2.set_ylabel('RD(θ)')
        ax2.grid(True, axis='y', alpha=0.3)

        plt.tight_layout()
        output_dir = 'result_image'
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, f'dssi_analysis_{spp.lower()}.png'), dpi=300, bbox_inches='tight')
        plt.close()


def print_DSSI_summary(dssi_results: Dict):
    """Print DSSI summary, one line per species"""
    print("\n" + "="*80)
    print("DSSI - DIRECTIONAL STRESS SENSITIVITY INDEX (per species, group-mean slopes, bootstrap 95% CI)")
    print("="*80)
    for spp, res in dssi_results.items():
        if 'error' in res:
            print(f"{spp}: {res['error']}")
            continue
        print(f"{spp}: DSSI_weak={res['DSSI_weak']:.3f} [{res['DSSI_weak_ci_low']:.3f}, {res['DSSI_weak_ci_high']:.3f}], "
              f"DSSI_var={res['DSSI_var']:.3f} [{res['DSSI_var_ci_low']:.3f}, {res['DSSI_var_ci_high']:.3f}], "
              f"most_sensitive={res['most_sensitive_view']}, views with RD defined={res['n_views_defined']}")


# ==============================================================================
# DFAI - DIRECTIONAL FUNCTIONAL ASYMMETRY INDEX
# Computed per functional modality (Fluo, IR) — BMP spec
# ==============================================================================

def _resolve_t(timepoint_idx: int, n_t: int) -> int:
    """Negative indices count from the end; out-of-range returns -1."""
    idx = timepoint_idx if timepoint_idx >= 0 else n_t + timepoint_idx
    return idx if 0 <= idx < n_t else -1


def _areas_at(plant_data: Dict, modality: str, views: List[str], t: int) -> Dict[str, float]:
    """{view: area at t} for the views observed at t (missing / NaN views left out)."""
    out = {}
    for v in views:
        arr = plant_data.get(modality, {}).get(v)
        if arr is not None and 0 <= t < len(arr) and np.isfinite(arr[t]):
            out[v] = float(arr[t])
    return out


def dfai_at(vis_areas: Dict[str, float], func_areas: Dict[str, float],
            all_zero_policy: str = 'nan') -> Dict:
    """DFAI at one timepoint from per-view areas.
    Usable view: Vis and functional area observed and Vis area > 0. FR = A_func / A_vis.
    All functional areas 0 (all_zero_detection): DFAI = NaN (policy 'nan', main) or
    0 (policy 'zero', the old behaviour). One view at 0 while others have signal is
    computed normally."""
    usable = [v for v in vis_areas if v in func_areas and vis_areas[v] > 0]
    if len(usable) < 2:
        return {'DFAI': np.nan, 'functional_ratios': {}, 'n_usable_views': len(usable),
                'all_zero_detection': False, 'error': 'Not enough views'}
    if all(func_areas[v] == 0 for v in usable):
        res = {'DFAI': np.nan if all_zero_policy == 'nan' else 0.0, 'functional_ratios': {},
               'n_usable_views': len(usable), 'all_zero_detection': True}
        if all_zero_policy == 'nan':
            res['error'] = 'all_zero_detection'
        return res
    functional_ratios = {v: func_areas[v] / vis_areas[v] for v in usable}
    FR_values = list(functional_ratios.values())
    max_FR, min_FR = float(np.max(FR_values)), float(np.min(FR_values))
    return {
        'DFAI': (max_FR - min_FR) / (max_FR + min_FR + 1e-9),
        'functional_ratios': functional_ratios,
        'max_FR': max_FR,
        'min_FR': min_FR,
        'preferred_view': max(functional_ratios, key=functional_ratios.get),
        'FR_range': max_FR - min_FR,
        'n_usable_views': len(usable),
        'all_zero_detection': False,
    }


def calculate_DFAI_snapshot(biomass_data: Dict, modalities: List[str],
                            views: List[str], timepoint_idx: int = -1,
                            all_zero_policy: str = 'nan') -> Dict:
    """
    DFAI at one timepoint for each functional modality (see dfai_at).
    Returns: results[plant][func_mod] = {DFAI, all_zero_detection, ...}
    """
    results = {}
    for plant_name, plant_data in biomass_data.items():
        if 'Vis' not in plant_data:
            results[plant_name] = {fm: {'DFAI': np.nan, 'error': 'Missing Vis'} for fm in FUNCTIONAL_MODALITIES}
            continue
        t = _resolve_t(timepoint_idx, len(plant_data['dates']))
        plant_results = {}
        for func_mod in FUNCTIONAL_MODALITIES:
            if func_mod not in modalities or func_mod not in plant_data:
                plant_results[func_mod] = {'DFAI': np.nan, 'error': f'Missing {func_mod}'}
                continue
            if t < 0:
                plant_results[func_mod] = {'DFAI': np.nan, 'error': 'Timepoint out of range'}
                continue
            res = dfai_at(_areas_at(plant_data, 'Vis', views, t),
                          _areas_at(plant_data, func_mod, views, t), all_zero_policy)
            res['timepoint_idx'] = timepoint_idx
            plant_results[func_mod] = res
        results[plant_name] = plant_results
    return results


def plot_DFAI_analysis(dfai_results: Dict, views: List[str], species: str = ""):
    """Plot DFAI analysis for each functional modality"""
    
    for func_mod in FUNCTIONAL_MODALITIES:
        plant_names = [p for p in dfai_results if func_mod in dfai_results[p] and 'error' not in dfai_results[p][func_mod]]
        if not plant_names:
            continue
        
        colors = ['green' if '-C-' in p else 'orange' for p in plant_names]
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'DFAI — {func_mod} vs Vis ({species})', fontsize=16, fontweight='bold')
        
        ax1 = axes[0, 0]
        dfai_values = [dfai_results[p][func_mod]['DFAI'] for p in plant_names]
        bars = ax1.bar(range(len(plant_names)), dfai_values, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        ax1.set_ylabel('DFAI')
        ax1.set_title('Directional Functional Asymmetry')
        ax1.set_xticks(range(len(plant_names)))
        ax1.set_xticklabels([p[:12] for p in plant_names], rotation=45, ha='right', fontsize=9)
        ax1.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, dfai_values):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax2 = axes[0, 1]
        for plant_name in plant_names:
            FR = dfai_results[plant_name][func_mod]['functional_ratios']
            view_names = [v for v in FR if v in views]
            view_indices = [views.index(v) for v in view_names]
            fr_values = [FR[v] for v in view_names]
            ax2.plot(view_indices, fr_values, 'o-', label=plant_name[:12], markersize=8, linewidth=2)
        ax2.set_xticks(range(len(views)))
        ax2.set_xticklabels([v.split('_')[1] + '°' for v in views])
        ax2.set_ylabel(f'FR ({func_mod}/Vis)')
        ax2.set_xlabel('View Angle')
        ax2.set_title('Functional Ratio Across Views')
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3)
        
        ax3 = axes[1, 0]
        view_counts = {v: 0 for v in views}
        for p in plant_names:
            pv = dfai_results[p][func_mod].get('preferred_view')
            if pv in view_counts:
                view_counts[pv] += 1
        bars3 = ax3.bar(range(len(views)), [view_counts[v] for v in views], color='steelblue', alpha=0.7, edgecolor='black')
        ax3.set_xticks(range(len(views)))
        ax3.set_xticklabels([v.split('_')[1] + '°' for v in views])
        ax3.set_ylabel('Number of Plants')
        ax3.set_title('Preferred View Distribution')
        ax3.grid(axis='y', alpha=0.3)
        for bar in bars3:
            if bar.get_height() > 0:
                ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{int(bar.get_height())}', ha='center', va='bottom', fontweight='bold')
        
        ax4 = axes[1, 1]
        ax4.axis('off')
        table_data = [['Plant', 'DFAI', 'Max FR', 'Min FR', 'Preferred']]
        for plant in plant_names:
            d = dfai_results[plant][func_mod]
            pref_view = d['preferred_view'].split('_')[1] + '°'
            table_data.append([plant[:12], f"{d['DFAI']:.3f}", f"{d['max_FR']:.3f}", f"{d['min_FR']:.3f}", pref_view])
        table = ax4.table(cellText=table_data, loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)
        for i in range(5):
            table[(0, i)].set_facecolor('#4472C4')
            table[(0, i)].set_text_props(weight='bold', color='white')
        ax4.set_title('DFAI Summary', fontweight='bold')
        
        plt.tight_layout()
        output_dir = 'result_image'
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, f'dfai_analysis_{species.lower()}_{func_mod.lower()}.png'), dpi=300, bbox_inches='tight')
        plt.close()


def print_DFAI_summary(dfai_results: Dict):
    """Print DFAI summary"""
    print("\n" + "="*80)
    print("DFAI - DIRECTIONAL FUNCTIONAL ASYMMETRY INDEX")
    print("="*80)
    for plant_name, mod_results in dfai_results.items():
        print(f"\n{plant_name}:")
        for func_mod, data in mod_results.items():
            if 'error' in data:
                print(f"  {func_mod}: {data['error']}")
                continue
            print(f"  {func_mod}: DFAI={data['DFAI']:.3f} | preferred={data['preferred_view']} | max_FR={data['max_FR']:.3f} | min_FR={data['min_FR']:.3f}")


# ==============================================================================
# DCI - DIRECTIONAL COMPENSATION INDEX
# Computed per functional modality (Fluo, IR) — BMP spec
# ==============================================================================

def dci_at(vis_areas: Dict[str, float], func_areas: Dict[str, float], views: List[str]) -> Dict:
    """DCI at one timepoint from per-view areas (Methods Eq. 31-33).
    weak view:  N_Vis(k) < mean_j N_Vis(j) - DCI_WEAK_SD (0.5) SD_j N_Vis(j)   (population SD, all views)
    expected:   N^_M(k) = N_Vis(k) * mean_j FR_M(j),  FR_M = N_M / N_Vis
    DCI      = 100 * (mean_{k in W} N_M(k) / N^_M(k) - 1)        (%, 0 = as expected)
    DCI_cons = share of weak views with N_M(k) > N^_M(k)          (in [0, 1])
    N_M(k) / N^_M(k) = FR_M(k) / mean FR_M, so DCI is unchanged by a common scale factor
    on either modality (scaled areas give the same value as native pixel counts).
    Undefined (NaN) when a view is missing, a Vis or functional mask is empty at any
    view, or no view is weak."""
    nan = {'DCI': np.nan, 'DCI_cons': np.nan, 'DCI_ratio': np.nan, 'weak_views': [],
           'n_usable_views': sum(v in vis_areas and v in func_areas for v in views)}
    if any(v not in vis_areas or v not in func_areas for v in views):
        return {**nan, 'error': 'missing view'}
    a_v = np.array([vis_areas[v] for v in views], dtype=float)
    a_f = np.array([func_areas[v] for v in views], dtype=float)
    if (a_v <= 0).any():
        return {**nan, 'error': 'empty Vis mask'}
    if (a_f <= 0).any():
        return {**nan, 'error': 'empty functional mask', 'all_zero_detection': bool(np.all(a_f == 0))}
    weak = a_v < a_v.mean() - DCI_WEAK_SD * a_v.std()
    if not weak.any():
        return {**nan, 'error': 'no weak view'}
    fr = a_f / a_v
    ratio = fr[weak] / fr.mean()                       # = N_M / N^_M at the weak views
    weak_views = [v for v, w in zip(views, weak) if w]
    return {
        'DCI': float(100 * (ratio.mean() - 1)),
        'DCI_cons': float(np.mean(ratio > 1)),
        'DCI_ratio': float(ratio.mean()),              # = 1 + DCI / 100
        'weak_views': weak_views,
        'compensated_views': [v for v, r in zip(weak_views, ratio) if r > 1],
        'n_usable_views': len(views),
        'all_zero_detection': False,
    }


def calculate_DCI(biomass_data: Dict, views: List[str], timepoint_idx: int = -1,
                  verbose: bool = True) -> Dict:
    """
    DCI (%) and DCI_cons of the weak structural views at one timepoint (see dci_at).
    (verbose is kept for call compatibility and no longer prints.)
    Returns: results[plant][func_mod] = {DCI, DCI_cons, DCI_ratio, weak_views, ...}
    """
    results = {}
    for plant_name, plant_data in biomass_data.items():
        if 'Vis' not in plant_data:
            results[plant_name] = {fm: {'DCI': np.nan, 'error': 'Missing Vis'} for fm in FUNCTIONAL_MODALITIES}
            continue
        t = _resolve_t(timepoint_idx, len(plant_data['dates']))
        vis_areas = _areas_at(plant_data, 'Vis', views, t)
        plant_results = {}
        for func_mod in FUNCTIONAL_MODALITIES:
            if func_mod not in plant_data:
                plant_results[func_mod] = {'DCI': np.nan, 'error': f'Missing {func_mod}'}
                continue
            if t < 0:
                plant_results[func_mod] = {'DCI': np.nan, 'error': 'Timepoint out of range'}
                continue
            plant_results[func_mod] = dci_at(vis_areas, _areas_at(plant_data, func_mod, views, t), views)
        results[plant_name] = plant_results
    return results


def plot_DCI_analysis(dci_results: Dict, views: List[str], species: str = ""):
    """Plot DCI analysis for each functional modality"""
    for func_mod in FUNCTIONAL_MODALITIES:
        plant_names = [p for p in dci_results if func_mod in dci_results[p] and 'error' not in dci_results[p][func_mod]]
        if not plant_names:
            continue
        colors = ['green' if '-C-' in p else 'orange' for p in plant_names]
        fig, ax = plt.subplots(figsize=(10, 6))
        vals = [dci_results[p][func_mod]['DCI'] for p in plant_names]
        bars = ax.bar(range(len(plant_names)), vals, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('DCI')
        ax.set_title(f'DCI — {func_mod} vs Vis ({species})', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(plant_names)))
        ax.set_xticklabels([p[:16] for p in plant_names], rotation=45, ha='right', fontsize=9)
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        plt.tight_layout()
        output_dir = 'result_image'
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, f'dci_analysis_{species.lower()}_{func_mod.lower()}.png'), dpi=300, bbox_inches='tight')
        plt.close()


def print_DCI_summary(dci_results: Dict):
    """Print DCI summary"""
    print("\n" + "="*80)
    print("DCI - DIRECTIONAL COMPENSATION INDEX")
    print("="*80)
    for plant_name, mod_results in dci_results.items():
        print(f"\n{plant_name}:")
        for func_mod, data in mod_results.items():
            if 'error' in data:
                print(f"  {func_mod}: {data['error']}")
                continue
            weak_count = len(data.get('weak_views', []))
            print(f"  {func_mod}: len(weak_views)={weak_count} | DCI={data['DCI']:.2f}% | "
                  f"DCI_cons={data['DCI_cons']:.3f} | above expectation={len(data.get('compensated_views', []))}")


# ==============================================================================
# VFSI - VERTICAL FUNCTION STRATIFICATION INDEX
# Computed per functional modality (Fluo, IR) — BMP spec
# ==============================================================================

def vfsi_thirds(masks: Dict, views: List[str]) -> Dict:
    """F_top, F_mid, F_bot of every functional mask, computed once so that VFSI can be
    re-evaluated for any timepoint or scenario without the masks.
    Each third is measured within the mask's OWN footprint (top/bottom of its own
    nonzero rows): Vis, Fluo and IR come from different cameras with no shared pixel
    grid, so the functional mask cannot be intersected with the Vis mask.
    Returns profile[plant][func_mod][view] = array (T, 3); a row is NaN when the mask is
    empty or its footprint is < 3 rows high (VFSI undefined for that view)."""
    profile = {}
    for plant_name, plant_data in masks.items():
        profile[plant_name] = {}
        for func_mod in FUNCTIONAL_MODALITIES:
            if func_mod not in plant_data:
                continue
            profile[plant_name][func_mod] = {}
            for view in views:
                if view not in plant_data[func_mod]:
                    continue
                rows = []
                for func_img in plant_data[func_mod][view]:
                    masked_rows = np.where(np.any(func_img > 0, axis=1))[0]
                    if len(masked_rows) == 0 or masked_rows.max() - masked_rows.min() + 1 < VFSI_MIN_ROWS:
                        rows.append((np.nan, np.nan, np.nan))
                        continue
                    y_top, y_bot = int(masked_rows.min()), int(masked_rows.max())
                    third = (y_bot - y_top + 1) // 3
                    func_crop = func_img[y_top:y_bot + 1, :]
                    rows.append((float(np.sum(func_crop[:third, :] > 0)),
                                 float(np.sum(func_crop[third:2 * third, :] > 0)),
                                 float(np.sum(func_crop[2 * third:, :] > 0))))
                profile[plant_name][func_mod][view] = np.array(rows, dtype=float).reshape(-1, 3)
    return profile


def vfsi_at(profile_mod: Dict[str, np.ndarray], views: List[str], t: int) -> Dict:
    """VFSI at one timepoint from the thirds of each view.
    VFSI(theta_k) = (F_top - F_bot) / (F_top + F_mid + F_bot + eps), the denominator being
    the total functional signal of the view. Aggregated across the defined views:
    VFSI_mean, VFSI_range (max - min), VFSI_var. Needs >= 2 defined views."""
    vfsi_per_view, f_top, f_mid, f_bot = {}, {}, {}, {}
    for view in views:
        arr = profile_mod.get(view)
        if arr is None or not (0 <= t < len(arr)) or not np.isfinite(arr[t]).all():
            continue
        F_top, F_mid, F_bot = arr[t]
        vfsi_per_view[view] = (F_top - F_bot) / (F_top + F_mid + F_bot + 1e-9)
        f_top[view], f_mid[view], f_bot[view] = F_top, F_mid, F_bot
    if len(vfsi_per_view) < 2:
        return {'VFSI_directional': vfsi_per_view, 'n_views_used': len(vfsi_per_view),
                'error': 'Not enough views with valid vertical stratification'}
    vals = np.array(list(vfsi_per_view.values()))
    return {
        'VFSI_directional': vfsi_per_view,   # {view: VFSI(theta_k)}
        'F_top_per_view': f_top,
        'F_mid_per_view': f_mid,
        'F_bot_per_view': f_bot,
        'VFSI_mean': float(np.mean(vals)),
        'VFSI_range': float(np.max(vals) - np.min(vals)),
        'VFSI_var': float(np.var(vals)),
        'most_topheavy_view': max(vfsi_per_view, key=vfsi_per_view.get),
        'most_bottomheavy_view': min(vfsi_per_view, key=vfsi_per_view.get),
        'n_views_used': len(vfsi_per_view),
    }


def calculate_VFSI(vfsi_profile: Dict, views: List[str], timepoint_idx: int = -1) -> Dict:
    """
    VFSI per viewing direction at one timepoint, aggregated across views (see vfsi_at).
    Returns: results[plant][func_mod] = {
        VFSI_directional, VFSI_mean, VFSI_range, VFSI_var,
        most_topheavy_view, most_bottomheavy_view
    }
    """
    results = {}
    for plant_name, plant_prof in vfsi_profile.items():
        plant_results = {}
        for func_mod in FUNCTIONAL_MODALITIES:
            if func_mod not in plant_prof:
                plant_results[func_mod] = {'error': f'Missing {func_mod}'}
                continue
            n_t = max((len(a) for a in plant_prof[func_mod].values()), default=0)
            t = _resolve_t(timepoint_idx, n_t)
            plant_results[func_mod] = (vfsi_at(plant_prof[func_mod], views, t) if t >= 0
                                       else {'error': 'Timepoint out of range'})
        results[plant_name] = plant_results
    return results


# ==============================================================================
# BMP — TIME-AVERAGED (all timepoints)
# DFAI / DCI / VFSI at every timepoint, then averaged per plant and functional
# modality over the timepoints where the metric is defined (#464):
#   <key>_avg    equal-session mean over defined timepoints (main)
#   <key>_avg_tw time-weighted mean: trapezoid integral over the intervals whose
#                two endpoints are both defined, divided by the summed length of
#                those intervals. An interval touching an undefined or missing
#                timepoint is removed from numerator and denominator, so no value
#                is interpolated across a gap (unlike dropna() + trapezoid).
# ==============================================================================

BMP_AVG_KEYS = {
    'DFAI': ['DFAI'],
    'DCI':  ['DCI', 'DCI_cons'],
    'VFSI': ['VFSI_mean', 'VFSI_range'],
}


def time_aggregate(values, days) -> Dict:
    """Equal-session and time-weighted means of a per-timepoint series (NaN = undefined)."""
    v = np.asarray(values, dtype=float)
    d = np.asarray(days, dtype=float)[:len(v)]
    defined = np.isfinite(v)
    ok = defined[:-1] & defined[1:]
    dt = np.diff(d)
    tw_days = float(np.sum(dt[ok])) if ok.any() else 0.0
    integral = float(np.sum(0.5 * (v[:-1][ok] + v[1:][ok]) * dt[ok])) if ok.any() else np.nan
    return {
        'avg': float(np.mean(v[defined])) if defined.any() else np.nan,
        'std': float(np.std(v[defined])) if defined.any() else np.nan,
        'n_timepoints': int(defined.sum()),
        'avg_tw': integral / tw_days if tw_days > 0 else np.nan,
        'tw_days': tw_days,
        'n_tw_intervals': int(ok.sum()),
    }


def calculate_BMP_all_timepoints(biomass_data: Dict, vfsi_profile: Dict, modalities: List[str],
                                 views: List[str]) -> Dict:
    """
    Returns: results[metric][plant][func_mod] = {
        <key>_avg, <key>_std, <key>_n_timepoints, <key>_avg_tw, <key>_tw_days,
        <key>_per_timepoint: array over all timepoints (NaN = undefined)
      } for each key in BMP_AVG_KEYS[metric]; DFAI also has DFAI_n_all_zero_timepoints and
      DFAI_avg_oldpolicy (all-zero timepoints counted as DFAI = 0).
    results['timepoint_rows']: one dict per (plant, func_mod, timepoint) for export (#467).
    """
    results = {m: {} for m in BMP_AVG_KEYS}
    rows = []
    for plant_name, plant_data in biomass_data.items():
        dates = plant_data['dates']
        days = parse_days(dates)
        for m in BMP_AVG_KEYS:
            results[m].setdefault(plant_name, {})
        for func_mod in FUNCTIONAL_MODALITIES:
            if func_mod not in modalities or func_mod not in plant_data or 'Vis' not in plant_data:
                for m in BMP_AVG_KEYS:
                    results[m][plant_name][func_mod] = {'error': f'Missing {func_mod}'}
                continue
            series = {k: np.full(len(dates), np.nan) for keys in BMP_AVG_KEYS.values() for k in keys}
            dfai_old = np.full(len(dates), np.nan)
            all_zero = np.zeros(len(dates), dtype=bool)
            prof = vfsi_profile.get(plant_name, {}).get(func_mod, {})
            for t in range(len(dates)):
                vis_a = _areas_at(plant_data, 'Vis', views, t)
                func_a = _areas_at(plant_data, func_mod, views, t)
                d = dfai_at(vis_a, func_a, 'nan')
                c = dci_at(vis_a, func_a, views)
                f = vfsi_at(prof, views, t)
                all_zero[t] = d.get('all_zero_detection', False)
                series['DFAI'][t] = d['DFAI']
                dfai_old[t] = 0.0 if all_zero[t] else d['DFAI']
                for k in ('DCI', 'DCI_cons'):
                    series[k][t] = c[k]
                for k in ('VFSI_mean', 'VFSI_range'):
                    series[k][t] = f.get(k, np.nan)
                rows.append({
                    'Plant': plant_name, 'Modality': func_mod, 'Timepoint_idx': t,
                    'Date': dates[t], 'Day': float(days[t]),
                    'DFAI': d['DFAI'], 'DFAI_oldpolicy': dfai_old[t],
                    'all_zero_detection': bool(all_zero[t]),
                    'DFAI_n_usable_views': d.get('n_usable_views', 0),
                    'DCI': c['DCI'], 'DCI_cons': c['DCI_cons'], 'DCI_ratio': c['DCI_ratio'],
                    'DCI_n_weak_views': len(c.get('weak_views', [])),
                    'DCI_weak_views': '|'.join(c.get('weak_views', [])),
                    'DCI_undefined_reason': c.get('error', ''),
                    'VFSI_mean': f.get('VFSI_mean', np.nan), 'VFSI_range': f.get('VFSI_range', np.nan),
                    'VFSI_n_views': f['n_views_used'] if 'n_views_used' in f else 0,
                })
            for metric, keys in BMP_AVG_KEYS.items():
                entry = {}
                for key in keys:
                    agg = time_aggregate(series[key], days)
                    for a, val in agg.items():
                        entry[f'{key}_{a}'] = val
                    entry[f'{key}_per_timepoint'] = series[key]
                if metric == 'DFAI':
                    entry['DFAI_n_all_zero_timepoints'] = int(all_zero.sum())
                    old = time_aggregate(dfai_old, days)
                    entry['DFAI_avg_oldpolicy'] = old['avg']
                    entry['DFAI_avg_tw_oldpolicy'] = old['avg_tw']
                if all(entry[f'{k}_n_timepoints'] == 0 for k in keys):
                    entry['error'] = 'No valid timepoints'
                results[metric][plant_name][func_mod] = entry
    results['timepoint_rows'] = rows
    return results


def print_BMP_avg_summary(bmp_avg_results: Dict):
    """Print time-averaged BMP summary"""
    print("\n" + "="*80)
    print("BMP - TIME-AVERAGED OVER DEFINED TIMEPOINTS (DFAI, DCI, VFSI)")
    print("="*80)
    for metric, keys in BMP_AVG_KEYS.items():
        print(f"\n[{metric}]")
        for plant_name, mod_results in bmp_avg_results[metric].items():
            parts = []
            for func_mod, data in mod_results.items():
                if 'error' in data:
                    parts.append(f"{func_mod}: {data['error']}")
                    continue
                for key in keys:
                    parts.append(f"{func_mod} {key}_avg={data[f'{key}_avg']:.3f}±{data[f'{key}_std']:.3f} "
                                 f"(n={data[f'{key}_n_timepoints']}, tw={data[f'{key}_avg_tw']:.3f})")
                if metric == 'DFAI':
                    parts[-1] += f" all-zero={data['DFAI_n_all_zero_timepoints']}"
            print(f"  {plant_name}: " + " | ".join(parts))


def plot_VFSI_analysis(vfsi_results: Dict, views: List[str], species: str = ""):
    """Plot VFSI analysis for each functional modality: directional profile + summary bar"""

    for func_mod in FUNCTIONAL_MODALITIES:
        plant_names = [
            p for p in vfsi_results
            if func_mod in vfsi_results[p] and 'error' not in vfsi_results[p][func_mod]
        ]
        if not plant_names:
            continue

        colors = ['green' if '-C-' in p else 'orange' for p in plant_names]

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(f'VFSI — {func_mod} vs Vis, across views ({species})', fontsize=16, fontweight='bold')

        # --- Panel 1: VFSI(theta_k) profile per plant across views ---
        ax1 = axes[0]
        for plant_name in plant_names:
            directional = vfsi_results[plant_name][func_mod]['VFSI_directional']
            view_names = [v for v in views if v in directional]
            view_indices = [views.index(v) for v in view_names]
            vals = [directional[v] for v in view_names]
            style = '-' if '-C-' in plant_name else '--'
            ax1.plot(view_indices, vals, marker='o', linestyle=style,
                     label=plant_name[:16], markersize=8, linewidth=2)
        ax1.axhline(0, color='gray', linestyle=':', alpha=0.6)
        ax1.set_xticks(range(len(views)))
        ax1.set_xticklabels([v.split('_')[1] + '°' for v in views])
        ax1.set_xlabel('View Angle')
        ax1.set_ylabel(f'VFSI(θ) — {func_mod}')
        ax1.set_title('Vertical Stratification per Viewing Direction')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)

        # --- Panel 2: summary bars (VFSI_mean with VFSI_range as error bar) ---
        ax2 = axes[1]
        means = [vfsi_results[p][func_mod]['VFSI_mean'] for p in plant_names]
        ranges = [vfsi_results[p][func_mod]['VFSI_range'] for p in plant_names]
        x = np.arange(len(plant_names))
        bars = ax2.bar(x, means, yerr=ranges, capsize=6, color=colors, alpha=0.7,
                        edgecolor='black', linewidth=1.5)
        ax2.axhline(0, color='gray', linestyle=':', alpha=0.6)
        ax2.set_ylabel('VFSI_mean (± range across views)')
        ax2.set_title('Overall Stratification & View-Dependence')
        ax2.set_xticks(x)
        ax2.set_xticklabels([p[:16] for p in plant_names], rotation=45, ha='right', fontsize=9)
        ax2.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, means):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                      f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

        plt.tight_layout()
        output_dir = 'result_image'
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, f'vfsi_analysis_{species.lower()}_{func_mod.lower()}.png'),
                     dpi=300, bbox_inches='tight')
        plt.close()


def print_VFSI_summary(vfsi_results: Dict):
    """Print VFSI summary"""
    print("\n" + "="*80)
    print("VFSI - VERTICAL FUNCTION STRATIFICATION INDEX (directional)")
    print("="*80)
    for plant_name, mod_results in vfsi_results.items():
        print(f"\n{plant_name}:")
        for func_mod, data in mod_results.items():
            if 'error' in data:
                print(f"  {func_mod}: {data['error']}")
                continue
            directional_str = ", ".join(f"{v}={val:.3f}" for v, val in data['VFSI_directional'].items())
            print(f"  {func_mod}: VFSI_mean={data['VFSI_mean']:.3f} | "
                  f"VFSI_range={data['VFSI_range']:.3f} | VFSI_var={data['VFSI_var']:.4f}")
            print(f"    per-view: {directional_str}")
            print(f"    most top-heavy view: {data['most_topheavy_view']} | "
                  f"most bottom-heavy view: {data['most_bottomheavy_view']}")


# ==============================================================================
# MDI - MODALITY DIVERGENCE INDEX
# Computed per functional modality (Fluo, IR) — BTM spec
# ==============================================================================

def mdi_from_series(vis, func, days) -> Dict:
    """MDI of one Vis / functional pair of area series.
    Each series is divided by its own maximum (+1e-9); d_i = |vis_n(t_i) - func_n(t_i)| at
    the observed days; MDI = trapezoid(d_i, days) / (days[-1] - days[0]). The trapezoid is
    taken over |difference| at the observation days (as in Methods), not over the
    absolute value of the linearly interpolated difference: an interval in which the sign
    of the difference changes contributes (|d_i| + |d_i+1|) / 2 x dt.
    Only timepoints where both areas are observed are used (missing = NaN dropped).
    Empty functional series (mask empty at every timepoint): func_n = 0, so MDI is the
    time-weighted mean of the normalized Vis area."""
    vis, func, days = (np.asarray(x, dtype=float) for x in (vis, func, days))
    both = np.isfinite(vis) & np.isfinite(func)
    vis, func, days = vis[both], func[both], days[both]
    if len(vis) == 0:
        return {'MDI': np.nan, 'MDI_unweighted': np.nan, 'divergence': np.array([]),
                'n_timepoints_used': 0, 'n_timepoints_missing': int((~both).sum()),
                'func_all_zero': False, 'error': 'No observed timepoint'}
    vis_n = vis / (float(np.max(vis)) + 1e-9)
    func_n = func / (float(np.max(func)) + 1e-9)
    divergence = np.abs(vis_n - func_n)
    mdi = (float(_trapz(divergence, days) / (days[-1] - days[0]))
           if len(days) > 1 and days[-1] > days[0] else np.nan)
    return {'MDI': mdi, 'MDI_unweighted': float(np.mean(divergence)), 'divergence': divergence,
            'n_timepoints_used': int(len(vis)), 'n_timepoints_missing': int((~both).sum()),
            'func_all_zero': bool(np.all(func == 0))}


def calculate_MDI(biomass_data: Dict, modalities: List[str], reference_view: str = 'SV_0') -> Dict:
    """
    MDI: time-weighted mean absolute divergence between max-normalized Vis and
    functional modality (see mdi_from_series), so that unequal sampling intervals
    (1-8 days) do not over-weight densely sampled periods.
    MDI_unweighted keeps the old per-snapshot mean for comparison.
    Returns: results[plant][func_mod] = {MDI, MDI_unweighted, divergence, counts}
    """
    results = {}
    for plant_name, plant_data in biomass_data.items():
        if 'Vis' not in plant_data or reference_view not in plant_data['Vis']:
            results[plant_name] = {fm: {'MDI': np.nan, 'error': 'Missing Vis'} for fm in FUNCTIONAL_MODALITIES}
            continue

        vis = np.asarray(plant_data['Vis'][reference_view], dtype=float)

        plant_results = {}
        for func_mod in FUNCTIONAL_MODALITIES:
            if func_mod not in modalities or func_mod not in plant_data:
                plant_results[func_mod] = {'MDI': np.nan, 'error': f'Missing {func_mod}'}
                continue
            if reference_view not in plant_data[func_mod]:
                plant_results[func_mod] = {'MDI': np.nan, 'error': f'Missing {reference_view}'}
                continue

            func = np.asarray(plant_data[func_mod][reference_view], dtype=float)
            min_len = min(len(vis), len(func))
            days = parse_days(plant_data['dates'][:min_len])
            plant_results[func_mod] = mdi_from_series(vis[:min_len], func[:min_len], days)

        results[plant_name] = plant_results

    return results


def plot_MDI_analysis(mdi_results: Dict, species: str = ""):
    """Plot MDI analysis for each functional modality"""
    for func_mod in FUNCTIONAL_MODALITIES:
        plant_names = [p for p in mdi_results if func_mod in mdi_results[p] and 'error' not in mdi_results[p][func_mod]]
        if not plant_names:
            continue
        colors = ['green' if '-C-' in p else 'orange' for p in plant_names]
        fig, ax = plt.subplots(figsize=(10, 6))
        vals = [mdi_results[p][func_mod]['MDI'] for p in plant_names]
        bars = ax.bar(range(len(plant_names)), vals, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('MDI')
        ax.set_title(f'MDI — Vis vs {func_mod} ({species})', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(plant_names)))
        ax.set_xticklabels([p[:16] for p in plant_names], rotation=45, ha='right', fontsize=9)
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        plt.tight_layout()
        output_dir = 'result_image'
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, f'mdi_analysis_{species.lower()}_{func_mod.lower()}.png'), dpi=300, bbox_inches='tight')
        plt.close()


def print_MDI_summary(mdi_results: Dict):
    """Print MDI summary"""
    print("\n" + "="*80)
    print("MDI - MODALITY DIVERGENCE INDEX")
    print("="*80)
    for plant_name, mod_results in mdi_results.items():
        print(f"\n{plant_name}:")
        for func_mod, data in mod_results.items():
            if 'error' in data:
                print(f"  {func_mod}: {data['error']}")
                continue
            print(f"  {func_mod}: MDI={data['MDI']:.4f}")


# ==============================================================================
# CMSI - CROSS-MODALITY SWITCHING INDEX
# Computed per functional modality (Fluo, IR) — BTM spec
# ==============================================================================

def cmsi_interval_labels(vis, func, days, func_mod: str,
                         delta_per_day: float = DEFAULT_PARAMS['cmsi_delta_per_day']) -> Tuple[List[str], np.ndarray]:
    """Label of each interval (t-1, t) for CMSI, and the rate difference (NaN if invalid).
    Rates are relative growth rates per day, (A(t) - A(t-1)) / A(t-1) / dt, defined only
    when A(t-1) > 0:
        missing          either modality not observed at t-1 or t
        invalid_onset    A(t-1) = 0 in a modality whose A(t) > 0 (no rate)
        no_detection     A(t-1) = 0 and A(t) = 0 in a modality (no rate)
        'Vis'/func_mod   both rates valid and gain_vis - gain_func >= delta (<= -delta)
        tie              both rates valid, |gain_vis - gain_func| < delta
    """
    vis, func = np.asarray(vis, dtype=float), np.asarray(func, dtype=float)
    dt = np.diff(np.asarray(days, dtype=float))
    labels, diffs = [], np.full(len(dt), np.nan)
    for i in range(len(dt)):
        v0, v1, f0, f1 = vis[i], vis[i + 1], func[i], func[i + 1]
        if not np.isfinite([v0, v1, f0, f1]).all():
            labels.append('missing')
        elif v0 > 0 and f0 > 0:
            diffs[i] = (v1 - v0) / v0 / dt[i] - (f1 - f0) / f0 / dt[i]
            labels.append('Vis' if diffs[i] >= delta_per_day else
                          func_mod if diffs[i] <= -delta_per_day else 'tie')
        elif (v0 == 0 and v1 > 0) or (f0 == 0 and f1 > 0):
            labels.append('invalid_onset')
        else:
            labels.append('no_detection')
    return labels, diffs


def cmsi_from_labels(labels: List[str], func_mod: str) -> Dict:
    """CMSI = switches / eligible pairs. Ties and invalid intervals are skipped: the
    dominant intervals are taken in time order and each consecutive pair of them is
    eligible, even when ties or invalid intervals lie between them. Undefined (NaN)
    with fewer than one eligible pair."""
    seq = [l for l in labels if l in ('Vis', func_mod)]
    n_pairs = max(len(seq) - 1, 0)
    switches = sum(seq[k] != seq[k - 1] for k in range(1, len(seq)))
    return {
        'CMSI': switches / n_pairs if n_pairs >= 1 else np.nan,
        'n_switches': int(switches),
        'n_eligible_pairs': int(n_pairs),
        'n_dominant_intervals': len(seq),
        'n_vis_dominant': int(sum(l == 'Vis' for l in seq)),
        'n_func_dominant': int(sum(l == func_mod for l in seq)),
        'n_tie_intervals': int(sum(l == 'tie' for l in labels)),
        'n_onset_intervals': int(sum(l == 'invalid_onset' for l in labels)),
        'n_no_detection_intervals': int(sum(l == 'no_detection' for l in labels)),
        'n_missing_intervals': int(sum(l == 'missing' for l in labels)),
        'n_total_intervals': len(labels),
    }


def calculate_CMSI(biomass_data: Dict, modalities: List[str], reference_view: str = 'SV_0',
                   delta_per_day: float = DEFAULT_PARAMS['cmsi_delta_per_day']) -> Dict:
    """
    CMSI: frequency of switching between Vis-dominant and functional-dominant investment
    (see cmsi_interval_labels and cmsi_from_labels). Gains are relative growth RATES per
    day because the sampling interval varies from 1 to 8 days.
    Returns: results[plant][func_mod] = {CMSI, n_switches, n_eligible_pairs, ...}
    """
    results = {}
    for plant_name, plant_data in biomass_data.items():
        if 'Vis' not in plant_data or reference_view not in plant_data['Vis']:
            results[plant_name] = {fm: {'CMSI': np.nan, 'error': 'Missing Vis'} for fm in FUNCTIONAL_MODALITIES}
            continue

        vis = np.asarray(plant_data['Vis'][reference_view], dtype=float)

        plant_results = {}
        for func_mod in FUNCTIONAL_MODALITIES:
            if func_mod not in modalities or func_mod not in plant_data:
                plant_results[func_mod] = {'CMSI': np.nan, 'error': f'Missing {func_mod}'}
                continue
            if reference_view not in plant_data[func_mod]:
                plant_results[func_mod] = {'CMSI': np.nan, 'error': f'Missing {reference_view}'}
                continue

            func = np.asarray(plant_data[func_mod][reference_view], dtype=float)
            min_len = min(len(vis), len(func))
            days = parse_days(plant_data['dates'][:min_len])
            labels, diffs = cmsi_interval_labels(vis[:min_len], func[:min_len], days,
                                                 func_mod, delta_per_day)
            plant_results[func_mod] = {**cmsi_from_labels(labels, func_mod),
                                       'labels': labels, 'rate_diff': diffs,
                                       'delta_per_day': float(delta_per_day)}

        results[plant_name] = plant_results

    return results


def plot_CMSI_analysis(cmsi_results: Dict, species: str = ""):
    """Plot CMSI analysis for each functional modality"""
    for func_mod in FUNCTIONAL_MODALITIES:
        plant_names = [p for p in cmsi_results if func_mod in cmsi_results[p] and 'error' not in cmsi_results[p][func_mod]]
        if not plant_names:
            continue
        colors = ['green' if '-C-' in p else 'orange' for p in plant_names]
        fig, ax = plt.subplots(figsize=(10, 6))
        vals = [cmsi_results[p][func_mod]['CMSI'] for p in plant_names]
        bars = ax.bar(range(len(plant_names)), vals, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('CMSI')
        ax.set_title(f'CMSI — Vis vs {func_mod} ({species})', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(plant_names)))
        ax.set_xticklabels([p[:16] for p in plant_names], rotation=45, ha='right', fontsize=9)
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        plt.tight_layout()
        output_dir = 'result_image'
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, f'cmsi_analysis_{species.lower()}_{func_mod.lower()}.png'), dpi=300, bbox_inches='tight')
        plt.close()


def print_CMSI_summary(cmsi_results: Dict):
    """Print CMSI summary"""
    print("\n" + "="*80)
    print("CMSI - CROSS-MODALITY SWITCHING INDEX")
    print("="*80)
    for plant_name, mod_results in cmsi_results.items():
        print(f"\n{plant_name}:")
        for func_mod, data in mod_results.items():
            if 'error' in data:
                print(f"  {func_mod}: {data['error']}")
                continue
            print(f"  {func_mod}: CMSI={data['CMSI']:.4f} | n_switches={data.get('n_switches', 0)}")


# ==============================================================================
# GTP_disp — DISPERSION OF TORTUOSITY ACROSS VIEWS (#345, optional, descriptive)
# ==============================================================================

def calculate_GTP_disp(com_results: Dict, views: List[str],
                       min_net_frac: float = DEFAULT_PARAMS['min_net_frac']) -> Dict:
    """GTP_disp = population SD (ddof = 0) of the Vis tortuosity over the views where it is
    defined; NaN with fewer than two such views. L_net (net displacement) per view is
    returned to check whether one view with a very small net displacement (tortuosity
    close to its definition limit L_net >= min_net_frac x median width) inflates the SD.
    Descriptive only: not part of the tested family."""
    out = {}
    for plant_name, plant_com in com_results.items():
        vis = plant_com.get('Vis', {})
        tort = {v: float(vis[v]['tortuosity']) for v in views if v in vis}
        valid = [x for x in tort.values() if np.isfinite(x)]
        out[plant_name] = {
            'GTP_disp': float(np.std(valid)) if len(valid) >= 2 else np.nan,
            'n_valid_views': len(valid),
            'tortuosity': tort,
            'L_net': {v: float(vis[v]['net_displacement']) for v in views if v in vis},
            'L_net_widths': {v: float(vis[v].get('net_displacement_widths', np.nan)) for v in views if v in vis},
            'SF': {v: float(vis[v].get('sideways_fraction', np.nan)) for v in views if v in vis},
            'L_net_min': {v: float(min_net_frac * vis[v]['median_width']) for v in views if v in vis},
        }
    return out


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================

def compute_series_phenotypes(biomass_data: Dict, vfsi_profile: Dict, modalities: List[str],
                              views: List[str], P: Dict, dfai_timepoint: int = -1) -> Dict:
    """Phenotypes computed from the area series and the VFSI thirds only. Used for the
    main run and re-run unchanged on the modified inputs of the IR zoom scenarios."""
    return {
        'Sync':    calculate_sync_score(biomass_data, modalities, 'SV_0', P['sfci_pct_threshold']),
        'MDI':     calculate_MDI(biomass_data, modalities, 'SV_0'),
        'CMSI':    calculate_CMSI(biomass_data, modalities, 'SV_0', P['cmsi_delta_per_day']),
        'DFAI':    calculate_DFAI_snapshot(biomass_data, modalities, views, dfai_timepoint),
        'DCI':     calculate_DCI(biomass_data, views, dfai_timepoint, verbose=False),
        'VFSI':    calculate_VFSI(vfsi_profile, views, dfai_timepoint),
        'BMP_avg': calculate_BMP_all_timepoints(biomass_data, vfsi_profile, modalities, views),
    }


def analyze_plant_phenotypes(data_dir: str, plant_names: List[str],
                            modalities: List[str] = ['Vis', 'Fluo', 'IR'],
                            views: List[str] = ['SV_0', 'SV_72', 'SV_144', 'SV_216'],
                            skip: int = 0,
                            dfai_timepoint: int = -1,
                            species: str = "",
                            scale_table: Optional[str] = None,
                            params: Optional[Dict] = None) -> Dict:
    """
    Main analysis pipeline.
    params: overrides for DEFAULT_PARAMS (sensitivity analysis).
    scale_table: path to scale_table.csv (scale_table.py); areas are divided by s**2
    and COM coordinates by s. None = raw pixels (old behaviour).
    BTP phenotypes (COM, SRI, DSSI): Vis only.
    BTM phenotypes (Sync/SFCI, MDI, CMSI): Vis vs Fluo AND Vis vs IR.
    BMP phenotypes (DFAI, DCI, VFSI): Fluo and IR vs Vis.
    """

    P = {**DEFAULT_PARAMS, **(params or {})}
    print("="*80)
    print("INTEGRATED PLANT PHENOTYPING v2: COM + SYNC + SRI + DSSI + DFAI + DCI + VFSI + MDI + CMSI")
    print("="*80)

    print("\n[1/8] Loading images...")
    all_images = load_multiview_images(data_dir, plant_names, modalities, views, skip)

    print("[2/8] Cleaning masks...")
    masks, geometry = prepare_masks(all_images, modalities, views)

    scales = None
    if scale_table:
        print(f"      Pixel scale: {scale_table} (species '{species}'; IR assumed constant)")
        scales = {p: load_scale_table(scale_table, species, masks[p]['dates'], modalities)
                  for p in masks}

    print("[3/8] Extracting biomass and VFSI thirds...")
    biomass_data = extract_biomass_multimodal(masks, modalities, views, scales)
    vfsi_profile = vfsi_thirds(masks, views)

    print("[4/8] Calculating BTP metrics (COM — Vis only)...")
    com_results = track_center_of_mass(masks, ['Vis'], views, geometry, scales,
                                       P['tpr_min_dx_frac'], P['tpr_angle_deg'], P['min_net_frac'])
    gtp_results = calculate_GTP_disp(com_results, views, P['min_net_frac'])
    del masks
    gc.collect()

    print(f"[5/8] Calculating BTM (SFCI, MDI, CMSI) and BMP (DFAI, DCI, VFSI; snapshot t={dfai_timepoint}"
          " and all timepoints)...")
    series = compute_series_phenotypes(biomass_data, vfsi_profile, modalities, views, P, dfai_timepoint)

    print(f"[6/8] Calculating SRI (R_min = {list(P['sri_r_min_grid'])})...")
    sri_grid = {r: calculate_SRI(biomass_data, views, r)
                for r in sorted(set(P['sri_r_min_grid']) | {P['sri_r_min']})}

    print(f"[7/8] Calculating DSSI (windows = {list(P['dssi_windows'])})...")
    dssi_windows = {w: calculate_DSSI(biomass_data, views, P['dssi_min_frac'], P['dssi_n_boot'],
                                      window_frac=w)
                    for w in sorted(set(P['dssi_windows']) | {1.0}, reverse=True)}

    print_sync_summary(series['Sync'])
    print_SRI_summary(sri_grid[P['sri_r_min']])
    print_DSSI_summary(dssi_windows[1.0])
    print_DFAI_summary(series['DFAI'])
    print_DCI_summary(series['DCI'])
    print_VFSI_summary(series['VFSI'])
    print_BMP_avg_summary(series['BMP_avg'])
    print_MDI_summary(series['MDI'])
    print_CMSI_summary(series['CMSI'])

    return {
        'biomass':      biomass_data,
        'vfsi_profile': vfsi_profile,
        'COM':          com_results,
        'GTP':          gtp_results,
        **series,
        'SRI':          sri_grid[P['sri_r_min']],
        'SRI_grid':     sri_grid,
        'DSSI':         dssi_windows[1.0],
        'DSSI_windows': dssi_windows,
        'scales':       scales,
        'geometry':     geometry,
        'params':       P,
        'modalities':   modalities,
        'views':        views,
    }


# ==============================================================================
# PER-PLANT SUMMARY COLUMNS
# Every column has a role:
#   main         phenotype, tested in group_statistics_* (one BH family per table)
#   sensitivity  alternative definition of a main phenotype, tested separately
#   diagnostic   counts / flags, never tested
# ==============================================================================

COLUMN_ROLES: Dict[str, str] = {}


def _val(d: Dict, key: str):
    """d[key] unless d is empty or holds an error (then NaN)."""
    return d.get(key, np.nan) if d and 'error' not in d else np.nan


def _cnt(d: Dict, key: str):
    """Count / flag that is reported even when the phenotype itself is undefined."""
    v = d.get(key, np.nan) if d else np.nan
    return int(v) if isinstance(v, (bool, np.bool_)) else v


def btm_bmp_columns(ph: Dict, plant: str) -> Tuple[Dict, Dict, Dict]:
    """(main, sensitivity, diagnostic) columns of the series phenotypes of one plant."""
    main, sens, diag = {}, {}, {}
    for fm in FUNCTIONAL_MODALITIES:
        s = ph['Sync'].get(plant, {}).get(fm, {})
        main[f'SFCI_Vis_{fm}_%'] = _val(s, 'sync_percent')
        diag[f'Mismatch_Vis_{fm}_%'] = _val(s, 'mismatch_percent')            # = 100 - SFCI
        sens[f'SFCI_A_Vis_{fm}_%'] = _val(s, 'sync_percent_A')
        sens[f'SFCI_B_Vis_{fm}_%'] = _val(s, 'sync_percent_B')
        for k in ('n_total_intervals', 'n_onset_intervals', 'n_onset_func', 'n_no_detection_intervals',
                  'n_missing_intervals', 'n_active_intervals', 'active_coverage',
                  'n_one_stable_one_changing', 'n_intervals_A', 'n_active_intervals_B'):
            diag[f'SFCI_Vis_{fm}_{k}'] = _cnt(s, k)
        diag[f'StressWarn_Vis_{fm}'] = ('YES' if s.get('stress_warning') else 'NO') if 'error' not in s else 'N/A'

        m = ph['MDI'].get(plant, {}).get(fm, {})
        main[f'MDI_Vis_{fm}'] = _val(m, 'MDI')
        diag[f'MDI_Vis_{fm}_n_timepoints_used'] = _cnt(m, 'n_timepoints_used')
        diag[f'MDI_Vis_{fm}_func_all_zero'] = _cnt(m, 'func_all_zero')

        c = ph['CMSI'].get(plant, {}).get(fm, {})
        main[f'CMSI_Vis_{fm}'] = _val(c, 'CMSI')
        for k in ('n_eligible_pairs', 'n_switches', 'n_onset_intervals', 'n_tie_intervals',
                  'n_no_detection_intervals', 'n_missing_intervals', 'n_vis_dominant', 'n_func_dominant'):
            diag[f'CMSI_Vis_{fm}_{k}'] = _cnt(c, k)

        # single-timepoint (dfai_timepoint) BMP values: descriptive only, the BMP
        # phenotypes of the paper are the time means (<key>_<fm>_avg below)
        d = ph['DFAI'].get(plant, {}).get(fm, {})
        diag[f'DFAI_{fm}_snapshot'] = _val(d, 'DFAI')
        diag[f'DFAI_{fm}_preferred'] = d.get('preferred_view', 'N/A') if 'error' not in d else 'N/A'
        diag[f'DFAI_{fm}_all_zero_detection'] = _cnt(d, 'all_zero_detection')

        c = ph['DCI'].get(plant, {}).get(fm, {})
        diag[f'DCI_{fm}_snapshot'] = _val(c, 'DCI')
        diag[f'DCI_cons_{fm}_snapshot'] = _val(c, 'DCI_cons')
        diag[f'DCI_{fm}_n_weak_views'] = len(c.get('weak_views', []))

        v = ph['VFSI'].get(plant, {}).get(fm, {})
        diag[f'VFSI_mean_{fm}_snapshot'] = _val(v, 'VFSI_mean')
        diag[f'VFSI_range_{fm}_snapshot'] = _val(v, 'VFSI_range')

        for metric, keys in BMP_AVG_KEYS.items():
            a = ph['BMP_avg'][metric].get(plant, {}).get(fm, {})
            for key in keys:
                main[f'{key}_{fm}_avg'] = a.get(f'{key}_avg', np.nan)
                sens[f'{key}_{fm}_avg_tw'] = a.get(f'{key}_avg_tw', np.nan)
                diag[f'{key}_{fm}_n_valid_timepoints'] = a.get(f'{key}_n_timepoints', 0)
                diag[f'{key}_{fm}_tw_days'] = a.get(f'{key}_tw_days', 0.0)
            if metric == 'DFAI':
                sens[f'DFAI_{fm}_avg_oldpolicy'] = a.get('DFAI_avg_oldpolicy', np.nan)
                diag[f'DFAI_{fm}_n_all_zero_timepoints'] = a.get('DFAI_n_all_zero_timepoints', 0)
    return main, sens, diag


def summary_row(results: Dict, plant: str) -> Dict:
    """One per-plant row: identifiers, then main, sensitivity and diagnostic columns."""
    P = results['params']
    main, sens, diag = {}, {}, {}

    vis_com = results['COM'].get(plant, {}).get('Vis', {})
    main['GTP'] = _nanmean([m['tortuosity'] for m in vis_com.values()])
    # TPR and the path quantities are reported with GTP but are not separate phenotypes
    com_keys = [('TPR', 'normalized_turning_points'),
                ('TPR_n_soft_turns', 'soft_turning_points'), ('TPR_n_hard_turns', 'hard_turning_points'),
                ('L_total_Vis', 'total_displacement'), ('L_net_Vis', 'net_displacement'),
                ('L_total_widths_Vis', 'total_displacement_widths'),
                ('L_net_widths_Vis', 'net_displacement_widths'),
                ('SF_Vis', 'sideways_fraction'),      # NaN where tortuosity is undefined
                ('Speed_per_day_Vis', 'mean_speed_per_day')]
    for col, key in com_keys:
        diag[col] = _nanmean([m[key] for m in vis_com.values()])
    diag['Tortuosity_Vis_n_valid_views'] = int(sum(np.isfinite(m['tortuosity']) for m in vis_com.values()))

    sri_main = results['SRI_grid'][P['sri_r_min']].get(plant, {})
    main['SRI'] = sri_main.get('SRI', np.nan)
    sens['SRI_day'] = sri_main.get('SRI_per_day', np.nan)       # mean of per-interval rates
    diag['SRI_n_valid_pairs'] = sri_main.get('n_valid_changes', 0)
    diag['SRI_frac_undefined'] = sri_main.get('frac_undefined_timepoints', np.nan)
    for r, res in results['SRI_grid'].items():
        if r == P['sri_r_min']:
            continue
        d = res.get(plant, {})
        sens[f'SRI_rmin{r:g}'] = d.get('SRI', np.nan)
        sens[f'SRI_day_rmin{r:g}'] = d.get('SRI_per_day', np.nan)
        diag[f'SRI_rmin{r:g}_n_valid_pairs'] = d.get('n_valid_changes', 0)
        diag[f'SRI_rmin{r:g}_frac_undefined'] = d.get('frac_undefined_timepoints', np.nan)

    m2, s2, d2 = btm_bmp_columns(results, plant)
    main.update(m2); sens.update(s2); diag.update(d2)

    for role, cols in (('main', main), ('sensitivity', sens), ('diagnostic', diag)):
        for c in cols:
            COLUMN_ROLES[c] = role
    return {'Plant': plant, 'Group': 'Control' if '-C-' in plant else 'Drought', **main, **sens, **diag}


def columns_with_role(df: pd.DataFrame, role: str) -> List[str]:
    return [c for c in df.columns if COLUMN_ROLES.get(c) == role and pd.api.types.is_numeric_dtype(df[c])]


# ==============================================================================
# IR ZOOM SENSITIVITY (#341): Millet and Sunflower only
#   main              s_IR = 1 over all timepoints (as in the main tables)
#   ir_stable_window  only the timepoints before the IR zoom change
#   ir_scale          s_IR = Fluo zoom factor at the change date, from that date on
# The zoom date is the first date at which the IR pot template (pot_reference.py,
# pot_reference_functional.csv) no longer matches at scale 1.
# ==============================================================================

IR_ZOOM_SPECIES = ('Millet', 'Sunflower')
IR_SENS_COLS = ['MDI_Vis_IR', 'SFCI_Vis_IR_%', 'CMSI_Vis_IR', 'DFAI_IR_avg',
                'DCI_IR_avg', 'DCI_cons_IR_avg', 'VFSI_mean_IR_avg', 'VFSI_range_IR_avg']


def detect_ir_zoom_date(pot_csv: str, species: str, threshold: float = IR_ZOOM_SCALE_THRESHOLD) -> Optional[str]:
    """First date whose median IR pot-template scale (visible pots) is < threshold."""
    t = pd.read_csv(pot_csv)
    t = t[(t.species == species) & (t.modality == 'IR') & t.visible.astype(bool)]
    med = t.groupby('date')['scale'].median().sort_index()
    changed = med[med < threshold]
    return str(changed.index[0]) if len(changed) else None


def fluo_zoom_factor(scale_table: str, species: str, date: str) -> float:
    """s_fluo(date) / s_fluo(previous date) from the scale table."""
    t = pd.read_csv(scale_table)
    t = t[t.species == species].sort_values('date').reset_index(drop=True)
    i = int(np.flatnonzero(t.date.to_numpy() == date)[0])
    return float(t.s_fluo.iloc[i] / t.s_fluo.iloc[i - 1])


def _slice_inputs(biomass: Dict, profile: Dict, k: int) -> Tuple[Dict, Dict]:
    """Keep the first k timepoints of every series."""
    bio = {p: {m: (d[:k] if m == 'dates' else {v: a[:k] for v, a in d.items()})
               for m, d in pdata.items()} for p, pdata in biomass.items()}
    prof = {p: {fm: {v: a[:k] for v, a in vd.items()} for fm, vd in pp.items()}
            for p, pp in profile.items()}
    return bio, prof


def _scale_ir(biomass: Dict, k: int, factor: float) -> Dict:
    """IR areas divided by s_IR**2 with s_IR = factor from timepoint k on."""
    bio = {}
    for p, pdata in biomass.items():
        bio[p] = dict(pdata)
        if 'IR' in pdata:
            bio[p]['IR'] = {}
            for v, a in pdata['IR'].items():
                s = np.ones(len(a))
                s[k:] = factor
                bio[p]['IR'][v] = np.asarray(a, dtype=float) / s ** 2
    return bio


def ir_zoom_scenarios(results: Dict, species: str, plants: List[str], zoom_date: str,
                      factor: float, s_coeffs: str) -> List[Dict]:
    """Per-plant IR phenotypes under the three scenarios (one row per plant x scenario)."""
    P, modalities, views = results['params'], results['modalities'], results['views']
    bio0, prof0 = results['biomass'], results['vfsi_profile']
    dates = bio0[plants[0]]['dates']
    k = dates.index(zoom_date)
    s_ir = f'IR=1|{factor:.4g}'
    scenarios = {
        'main':             (bio0, prof0, f's_IR = 1, all {len(dates)} timepoints', s_coeffs),
        'ir_stable_window': (*_slice_inputs(bio0, prof0, k),
                             f'{k} timepoints before IR zoom date {zoom_date} (last {dates[k-1]})', s_coeffs),
        'ir_scale':         (_scale_ir(bio0, k, factor), prof0,
                             f's_IR = {factor:.4f} (Fluo zoom factor) from {zoom_date}',
                             s_coeffs.replace('IR=1', s_ir)),
    }
    rows = []
    for name, (bio, prof, detail, s_str) in scenarios.items():
        ph = compute_series_phenotypes(bio, prof, modalities, views, P)
        for p in plants:
            main, _, diag = btm_bmp_columns(ph, p)
            rows.append({'Species': species, 'Plant': p,
                         'Group': 'Control' if '-C-' in p else 'Drought',
                         'scenario': name, 'scenario_detail': detail,
                         'ir_zoom_date': zoom_date, 'n_timepoints': len(bio[p]['dates']),
                         **{c: main[c] for c in IR_SENS_COLS},
                         **{c: v for c, v in diag.items() if '_IR' in c and not isinstance(v, str)},
                         's_coeffs': s_str})
    return rows


def ir_sensitivity_stats(df_plants: pd.DataFrame) -> pd.DataFrame:
    """Drought effect per scenario x species x phenotype: means, D - C, sign, Welch p and
    BH FDR (family = all rows of one scenario), and whether the sign matches 'main'."""
    out = []
    for scen, sub in df_plants.groupby('scenario', sort=False):
        st = compute_group_statistics(sub, 'Species', IR_SENS_COLS)
        st.insert(0, 'scenario', scen)
        out.append(st)
    res = pd.concat(out, ignore_index=True)
    res['Effect_D_minus_C'] = res['Mean_Drought'] - res['Mean_Control']
    res['Sign'] = np.sign(res['Effect_D_minus_C'])
    res['Direction'] = res['Sign'].map({1.0: 'D>C', -1.0: 'D<C', 0.0: 'D=C'}).fillna('undefined')
    main_sign = res[res.scenario == 'main'].set_index(['Species', 'Metric'])['Sign']
    res['Sign_matches_main'] = [bool(main_sign.get((s, m), np.nan) == sg)
                                for s, m, sg in zip(res.Species, res.Metric, res.Sign)]
    return res


# ==============================================================================
# GROUP STATISTICS: MEAN ± STD + T-TEST (Control vs Drought)
# ==============================================================================

# Columns that are species-level (identical across replicate rows within a species)
# and therefore invalid for a per-plant t-test.
# (DSSI is now reported per species with a bootstrap CI in dssi_species.csv and is
# no longer a column of the per-plant table; the set is kept as a safeguard.)
SPECIES_LEVEL_COLS = {'DSSI_weak', 'DSSI_var'}

def benjamini_hochberg_fdr(pvals: np.ndarray, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """
    Benjamini-Hochberg FDR correction, applied over the ENTIRE set of p-values
    passed in (i.e. the whole family of tests in a table — e.g. all
    metric x species rows together), not per-metric or per-species subsets.

    NaN p-values (tests that couldn't be run, e.g. n<2 in a group) are
    excluded from the ranking/correction and returned as NaN.

    Procedure:
      1. Rank the m valid p-values ascending: p(1) <= p(2) <= ... <= p(m)
      2. q(i) = p(i) * m / i
      3. Enforce monotonicity by taking a running minimum from i=m down to i=1
      4. Cap at 1.0
      Reject H0 (declare significant) where q <= alpha.

    Returns (q_values, reject) as arrays aligned to the original input order.
    """
    pvals = np.asarray(pvals, dtype=float)
    q_values = np.full_like(pvals, np.nan, dtype=float)
    reject = np.zeros_like(pvals, dtype=bool)

    valid_mask = ~np.isnan(pvals)
    valid_p = pvals[valid_mask]
    m = len(valid_p)
    if m == 0:
        return q_values, reject

    order = np.argsort(valid_p)                 # ascending
    ranked_p = valid_p[order]
    ranks = np.arange(1, m + 1)

    raw_q = ranked_p * m / ranks
    # enforce monotonicity: q(i) = min(q(i), q(i+1), ..., q(m))
    adj_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    adj_q = np.clip(adj_q, 0, 1)

    # scatter back to original (within the valid subset) order
    q_for_valid = np.empty(m, dtype=float)
    q_for_valid[order] = adj_q

    q_values[valid_mask] = q_for_valid
    reject[valid_mask] = q_for_valid <= alpha

    return q_values, reject


def compute_group_statistics(df: pd.DataFrame, species_col: str = None,
                             metrics: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Compute mean, std per group (Control vs Drought) for each metric, plus a Welch's
    t-test (unequal variance, appropriate for small/unequal n) between Control and Drought.

    metrics: the columns to test (the family). None = every numeric column except the
    identifiers and SPECIES_LEVEL_COLS (old behaviour).
    If species_col is provided, stats are computed separately per species.
    If species_col is None, stats are pooled across all species/plants.
    """
    if metrics is None:
        exclude_cols = {'Plant', 'Group'} | ({species_col} if species_col else set()) | SPECIES_LEVEL_COLS
        metrics = [c for c in df.columns
                   if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]

    rows = []
    species_list = df[species_col].unique() if species_col else [None]

    for spp in species_list:
        sub = df[df[species_col] == spp] if species_col else df
        ctrl = sub[sub['Group'] == 'Control']
        drt  = sub[sub['Group'] == 'Drought']

        for metric in metrics:
            c_vals = ctrl[metric].dropna().to_numpy(dtype=float)
            d_vals = drt[metric].dropna().to_numpy(dtype=float)

            if len(c_vals) < 2 or len(d_vals) < 2:
                t_stat, p_val = np.nan, np.nan
            else:
                t_stat, p_val = stats.ttest_ind(c_vals, d_vals, equal_var=False, nan_policy='omit')

            rows.append({
                'Species':       spp if spp is not None else 'All (pooled)',
                'Metric':        metric,
                'N_Control':     len(c_vals),
                'Mean_Control':  np.mean(c_vals) if len(c_vals) else np.nan,
                'Std_Control':   np.std(c_vals, ddof=1) if len(c_vals) > 1 else np.nan,
                'N_Drought':     len(d_vals),
                'Mean_Drought':  np.mean(d_vals) if len(d_vals) else np.nan,
                'Std_Drought':   np.std(d_vals, ddof=1) if len(d_vals) > 1 else np.nan,
                't_stat':        t_stat,
                'p_value':       p_val,
                'sig_p<0.05':    bool(p_val < ALPHA) if not np.isnan(p_val) else False,
            })

    stats_df = pd.DataFrame(rows)

    # FDR correction (Benjamini-Hochberg) across the WHOLE table of tests built
    # above — every species x metric row together, not per-metric or per-species subsets.
    q_values, reject = benjamini_hochberg_fdr(stats_df['p_value'].values, alpha=ALPHA)
    stats_df['p_value_fdr'] = q_values
    stats_df['sig_fdr<0.05'] = reject

    return stats_df


def print_group_statistics(stats_df: pd.DataFrame, title: str):
    print("\n" + "="*120)
    print(title)
    print("="*120)
    print("NOTE: DSSI is species-level (group-mean slopes, bootstrap CI): see dssi_species.csv.")
    print("NOTE: undefined metrics are NaN and dropped per test — N_Control / N_Drought")
    print("      give the number of plants actually used.")
    print("NOTE: n=3 per group gives very low statistical power; treat p-values as")
    print("      exploratory signal, not confirmatory evidence.")
    print("NOTE: 'p_value' is the raw, uncorrected Welch's t-test p-value.")
    print("      'p_value_fdr' is the Benjamini-Hochberg FDR-adjusted q-value,")
    print("      computed across ALL rows in this table (the whole family of tests")
    print("      shown here). 'sig_fdr<0.05' (q<=0.05) is the more conservative,")
    print("      multiple-comparisons-aware significance call; 'sig_p<0.05' alone")
    print("      should not be used to claim significance without also checking it.")
    pd.set_option('display.max_rows', None)
    pd.set_option('display.width', None)
    print(stats_df.to_string(index=False))

# ==============================================================================
# EXECUTION
# ==============================================================================

# Folder layout (final_submission/):  code/  inputs/  results/
# The mask images (<Species>-<C|D>-<n>-Groundtruth/<Modality>_<View>/*.png) are read from
# BIDIM_DATA_DIR, by default the folder that contains final_submission/.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get('BIDIM_DATA_DIR', os.path.dirname(ROOT))
# per-species pixel scale from scale_table.py (camera change = joint Vis+Fluo event pooled over species; later Fluo steps per species; IR s = 1)
SCALE_TABLE = os.path.join(ROOT, "inputs", "scale_table.csv")
POT_REFERENCE_FUNCTIONAL = os.path.join(ROOT, "inputs", "pot_reference_functional.csv")
# v2 outputs go to their own folder so the fin_simp.py tables stay untouched
OUTPUT_DIR = os.path.join(ROOT, 'results')
VIEWS = ['SV_0', 'SV_72', 'SV_144', 'SV_216']
MODALITIES = ['Vis', 'Fluo', 'IR']

BATCHES = {
    "Buckwheat": {
        "plants": [
            "Buckwheat-C-1-Groundtruth", "Buckwheat-C-2-Groundtruth", "Buckwheat-C-3-Groundtruth",
            "Buckwheat-D-1-Groundtruth", "Buckwheat-D-2-Groundtruth", "Buckwheat-D-3-Groundtruth",
        ],
        "dfai_timepoint": 5,
    },
    "Sunflower": {
        "plants": [
            "Sunflower-C-1-Groundtruth", "Sunflower-C-2-Groundtruth", "Sunflower-C-3-Groundtruth",
            "Sunflower-D-1-Groundtruth", "Sunflower-D-2-Groundtruth", "Sunflower-D-3-Groundtruth",
        ],
        "dfai_timepoint": 11,
    },
    "GreenBasil": {
        "plants": [
            "GreenBasil-C-1-Groundtruth", "GreenBasil-C-2-Groundtruth", "GreenBasil-C-3-Groundtruth",
            "GreenBasil-D-1-Groundtruth", "GreenBasil-D-2-Groundtruth", "GreenBasil-D-3-Groundtruth",
        ],
        "dfai_timepoint": 18,
    },
    "Millet": {
        "plants": [
            "Millet-C-1-Groundtruth", "Millet-C-2-Groundtruth", "Millet-C-3-Groundtruth",
            "Millet-D-1-Groundtruth", "Millet-D-2-Groundtruth", "Millet-D-3-Groundtruth",
        ],
        "dfai_timepoint": 27,
    },
}


def _group(plant: str) -> str:
    return 'Control' if '-C-' in plant else 'Drought'


def export_rows(results: Dict, species: str, plants: List[str], out: Dict[str, list]):
    """Append the long-format rows of one species to the export lists in out."""
    for plant in plants:
        group = _group(plant)
        bio = results['biomass'][plant]
        dates = bio['dates']
        ident = {'Species': species, 'Plant': plant, 'Group': group}

        for modality in MODALITIES:
            for view in VIEWS:
                arr = bio.get(modality, {}).get(view)
                if arr is None:
                    continue
                for t, area in enumerate(arr):
                    out['biomass'].append({**ident, 'Modality': modality, 'View': view,
                                           'Timepoint_idx': t, 'Date': dates[t],
                                           'Biomass_px': float(area)})

        for view in VIEWS:
            com = results['COM'].get(plant, {}).get('Vis', {}).get(view)
            if com is None:
                continue
            for t, (x_com, y_com) in enumerate(com['COM_trajectory']):
                out['com'].append({**ident, 'View': view, 'Timepoint_idx': t, 'Date': dates[t],
                                   'X_com': float(x_com), 'Y_com': float(y_com),
                                   'Step_valid_from_prev': bool(com['step_valid'][t - 1]) if t > 0 else None})

        # SFCI and CMSI labels per interval
        for fm in FUNCTIONAL_MODALITIES:
            s = results['Sync'].get(plant, {}).get(fm, {})
            c = results['CMSI'].get(plant, {}).get(fm, {})
            if 'error' in s or 'error' in c:
                continue
            vis, func = bio['Vis']['SV_0'], bio[fm]['SV_0']
            days = parse_days(dates)
            for i in range(len(s['labels_vis'])):
                out['intervals'].append({
                    **ident, 'Modality': fm, 'Interval_idx': i,
                    'Date_from': dates[i], 'Date_to': dates[i + 1], 'dt_days': float(days[i + 1] - days[i]),
                    'Vis_prev': float(vis[i]), 'Vis_curr': float(vis[i + 1]),
                    'Func_prev': float(func[i]), 'Func_curr': float(func[i + 1]),
                    'SFCI_label_Vis': s['labels_vis'][i], 'SFCI_label_func': s['labels_func'][i],
                    'pct_change_Vis': float(s['slope_vis'][i]), 'pct_change_func': float(s['slope_func'][i]),
                    'CMSI_label': c['labels'][i], 'CMSI_rate_diff': float(c['rate_diff'][i]),
                })

        dci_d = results['DCI'].get(plant, {})
        for fm in FUNCTIONAL_MODALITIES:
            d = dci_d.get(fm, {})
            out['dci_defined'].append({**ident, 'Modality': fm,
                                       'DCI_defined': bool(np.isfinite(_val(d, 'DCI'))),
                                       'Reason': d.get('error', '')})

        g = results['GTP'][plant]
        row = {**ident, 'GTP_disp': g['GTP_disp'], 'n_valid_views': g['n_valid_views']}
        for v in VIEWS:
            row[f'tortuosity_{v}'] = g['tortuosity'].get(v, np.nan)
            row[f'L_net_{v}'] = g['L_net'].get(v, np.nan)
            row[f'L_net_min_{v}'] = g['L_net_min'].get(v, np.nan)
            row[f'L_net_widths_{v}'] = g['L_net_widths'].get(v, np.nan)
            row[f'SF_{v}'] = g['SF'].get(v, np.nan)
        out['gtp'].append(row)

    for r in results['BMP_avg']['timepoint_rows']:
        out['bmp_timepoints'].append({'Species': species, 'Group': _group(r['Plant']), **r})

    for w, dssi in results['DSSI_windows'].items():
        d = dssi.get(species, {})
        if 'error' in d:
            continue
        row = {k: d[k] for k in ('species', 'window_frac', 'window_n_timepoints', 'window_days',
                                 'full_span_days', 'DSSI_weak', 'DSSI_weak_ci_low', 'DSSI_weak_ci_high',
                                 'DSSI_var', 'DSSI_var_ci_low', 'DSSI_var_ci_high',
                                 'most_sensitive_view', 'n_views_defined', 'n_boot',
                                 'n_boot_defined', 'n_boot_var_defined')}
        for v, rd in d['RD_per_view'].items():
            row[f'RD_{v}'] = rd['RD']
            row[f'slope_C_{v}'] = rd['slope_control']
            row[f'slope_D_{v}'] = rd['slope_drought']
        out['dssi'].append(row)
        for plant, per_view in d['fits'].items():
            for v, f in per_view.items():
                base = {'Species': species, 'window_frac': w, 'Plant': plant, 'Group': _group(plant), 'View': v}
                out['dssi_fit_params'].append({**base, **{k: f[k] for k in
                                               ('slope', 'intercept', 'rmse', 'r2', 'n_points')}})
                for day, area, fit, res in zip(f['days'], f['area'], f['fitted'], f['residual']):
                    out['dssi_fits'].append({**base, 'Day': float(day), 'Area': float(area),
                                             'Fitted': float(fit), 'Residual': float(res)})


def bmp_valid_counts(bmp_tp: pd.DataFrame) -> pd.DataFrame:
    """#464: timepoints with each BMP value defined, per species x modality x treatment."""
    g = bmp_tp.groupby(['Species', 'Modality', 'Group'], sort=False)
    out = g.size().rename('n_plant_timepoints').to_frame()
    out['n_plants'] = g['Plant'].nunique()
    for k in ('DFAI', 'DCI', 'DCI_cons', 'VFSI_mean', 'VFSI_range'):
        out[f'n_valid_{k}'] = g[k].apply(lambda x: int(np.isfinite(x.to_numpy(dtype=float)).sum()))
    out['n_all_zero_detection'] = g['all_zero_detection'].sum()
    return out.reset_index()


def bmp_weighting_comparison(df_all: pd.DataFrame) -> pd.DataFrame:
    """#464: equal-session vs time-weighted mean of each BMP phenotype, per plant."""
    rows = []
    for _, r in df_all.iterrows():
        for fm in FUNCTIONAL_MODALITIES:
            for keys in BMP_AVG_KEYS.values():
                for key in keys:
                    eq, tw = r[f'{key}_{fm}_avg'], r[f'{key}_{fm}_avg_tw']
                    rows.append({'Species': r['Species'], 'Plant': r['Plant'], 'Group': r['Group'],
                                 'Modality': fm, 'Metric': key, 'equal_session_mean': eq,
                                 'time_weighted_mean': tw, 'difference_tw_minus_eq': tw - eq,
                                 'n_valid_timepoints': r[f'{key}_{fm}_n_valid_timepoints'],
                                 'tw_days': r[f'{key}_{fm}_tw_days']})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys

    batches = {k: v for k, v in BATCHES.items() if len(sys.argv) < 2 or k in sys.argv[1:]}
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    init_run_info(SCALE_TABLE)
    print("RUN:", json.dumps(RUN_INFO))

    out = {k: [] for k in ('biomass', 'com', 'intervals', 'dci_defined', 'gtp', 'bmp_timepoints',
                           'dssi', 'dssi_fits', 'dssi_fit_params', 'ir_zoom')}
    all_summary_frames = []
    s_by_species, manifest_scales, ir_zoom_info = {}, {}, {}

    for species, cfg in batches.items():
        print("\n" + "="*120)
        print(f"ANALYZING {species.upper()}")
        print("="*120)

        results = analyze_plant_phenotypes(
            DATA_DIR, cfg["plants"], modalities=MODALITIES, views=VIEWS, skip=0,
            dfai_timepoint=cfg["dfai_timepoint"], species=species, scale_table=SCALE_TABLE,
        )
        first = cfg["plants"][0]
        s_by_species[species] = s_coeff_string(results['scales'][first])
        manifest_scales[species] = {'dates': results['biomass'][first]['dates'],
                                    **{m: [float(x) for x in s] for m, s in results['scales'][first].items()}}

        export_rows(results, species, cfg["plants"], out)

        df = pd.DataFrame([summary_row(results, p) for p in cfg["plants"]])
        df.insert(0, 'Species', species)
        all_summary_frames.append(df)
        print("\n" + "-"*120)
        print(f"SUMMARY TABLE — {species} (main columns)")
        print("-"*120)
        print(df[['Plant', 'Group'] + columns_with_role(df, 'main')].to_string(index=False))

        if species in IR_ZOOM_SPECIES:
            zoom_date = detect_ir_zoom_date(POT_REFERENCE_FUNCTIONAL, species)
            factor = fluo_zoom_factor(SCALE_TABLE, species, zoom_date)
            ir_zoom_info[species] = {'ir_zoom_date': zoom_date, 's_IR_factor': factor}
            print(f"\nIR zoom sensitivity: zoom date {zoom_date}, s_IR = {factor:.4f}")
            out['ir_zoom'] += ir_zoom_scenarios(results, species, cfg["plants"], zoom_date, factor,
                                                s_by_species[species])

        del results
        gc.collect()

    # ==========================================================================
    # TABLES AND GROUP STATISTICS
    # ==========================================================================
    def save(df: pd.DataFrame, name: str):
        stamp(df, s_by_species).to_csv(os.path.join(OUTPUT_DIR, name), index=False)

    df_all = pd.concat(all_summary_frames, ignore_index=True)
    save(df_all, 'all_summary_data.csv')
    save(pd.DataFrame([{'Column': c, 'Role': COLUMN_ROLES.get(c, 'identifier')} for c in df_all.columns]),
         'column_roles.csv')

    main_cols = columns_with_role(df_all, 'main')
    sens_cols = columns_with_role(df_all, 'sensitivity')

    stats_per_species = compute_group_statistics(df_all, 'Species', main_cols)
    print_group_statistics(stats_per_species,
        "GROUP STATISTICS — MAIN PHENOTYPES, WELCH'S T-TEST (Control vs Drought), PER SPECIES")
    save(stats_per_species, 'group_statistics_per_species.csv')

    stats_pooled = compute_group_statistics(df_all, None, main_cols)
    save(stats_pooled, 'group_statistics_pooled.csv')

    # sensitivity variants: their own BH family, never mixed with the main one
    stats_sens = compute_group_statistics(df_all, 'Species', sens_cols)
    save(stats_sens, 'group_statistics_sensitivity_per_species.csv')

    save(pd.DataFrame(out['biomass']), 'biomass_timeseries.csv')
    save(pd.DataFrame(out['com']), 'com_trajectory.csv')
    save(pd.DataFrame(out['intervals']), 'sfci_cmsi_intervals.csv')
    save(pd.DataFrame(out['dci_defined']), 'dci_defined.csv')
    save(pd.DataFrame(out['dssi']), 'dssi_species.csv')
    save(pd.DataFrame(out['dssi_fits']), 'dssi_fits.csv')
    save(pd.DataFrame(out['dssi_fit_params']), 'dssi_fit_params.csv')

    bmp_tp = pd.DataFrame(out['bmp_timepoints'])
    save(bmp_tp, 'bmp_timepoints.csv')
    save(bmp_valid_counts(bmp_tp), 'bmp_valid_counts.csv')
    save(bmp_weighting_comparison(df_all), 'bmp_weighting_comparison.csv')

    gtp = pd.DataFrame(out['gtp'])
    save(gtp, 'gtp_disp.csv')
    gtp_desc = (gtp.groupby(['Species', 'Group'])['GTP_disp']
                   .agg(n_defined='count', mean='mean', sd='std', median='median').reset_index())
    save(gtp_desc, 'gtp_disp_descriptive.csv')

    # GTP with its path quantities (Methods 3.1.1.1): group means of GTP, L_net in plant
    # widths, L_net as % of the species' control mean (px at first-date scale) and SF.
    gcols = ['GTP', 'L_net_Vis', 'L_net_widths_Vis', 'L_total_widths_Vis', 'SF_Vis']
    gd = df_all.groupby(['Species', 'Group'], sort=False)[gcols].agg(['mean', 'std'])
    gd.columns = [f'{a}_{b}' for a, b in gd.columns]
    gd = gd.reset_index()
    ctrl_lnet = gd[gd.Group == 'Control'].set_index('Species')['L_net_Vis_mean']
    gd['L_net_pct_of_control'] = 100 * gd.L_net_Vis_mean / gd.Species.map(ctrl_lnet)
    save(gd, 'gtp_descriptive.csv')
    print("\nGTP AND PATH QUANTITIES (group means)")
    print(gd[['Species', 'Group', 'GTP_mean', 'L_net_widths_Vis_mean', 'L_net_pct_of_control',
              'SF_Vis_mean']].round(3).to_string(index=False))

    if out['ir_zoom']:
        ir_plants = pd.DataFrame(out['ir_zoom'])
        save(ir_plants, 'ir_zoom_sensitivity_plants.csv')
        ir_stats = ir_sensitivity_stats(ir_plants)
        save(ir_stats, 'ir_zoom_sensitivity.csv')
        print("\nIR ZOOM SENSITIVITY (Millet, Sunflower) — sign of the drought effect per scenario")
        print(ir_stats.pivot_table(index=['Species', 'Metric'], columns='scenario',
                                   values='Direction', aggfunc='first').to_string())

    with open(os.path.join(OUTPUT_DIR, 'run_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump({**RUN_INFO, 'params': {**{k: (list(v) if isinstance(v, tuple) else v)
                                             for k, v in DEFAULT_PARAMS.items()},
                                          'mask_threshold': MASK_THRESHOLD, 'kernel': KERNEL,
                                          'dci_weak_sd': DCI_WEAK_SD, 'vfsi_min_rows': VFSI_MIN_ROWS,
                                          'dssi_seed': DSSI_SEED, 'alpha': ALPHA,
                                          'ir_zoom_scale_threshold': IR_ZOOM_SCALE_THRESHOLD},
                   'species': list(batches), 's_coeffs': s_by_species, 's_per_date': manifest_scales,
                   'ir_zoom': ir_zoom_info,
                   'outputs': sorted(f for f in os.listdir(OUTPUT_DIR) if f.endswith('.csv'))},
                  f, indent=1)

    print("\n" + "="*120)
    print(f"✅ ALL ANALYSES COMPLETE — outputs in {OUTPUT_DIR}")
    print("="*120)
