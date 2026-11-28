"""
Probability of Blizzard Conditions
-----------------------------------
Downloads GFS forecast data and computes the probability of blizzard conditions
(sustained winds > 30.5 kts AND snow falling) across multiple GFS model runs.

Uses MEDIAN outputs from multiple GFS cycles for a time-lagged deterministic ensemble.
"""

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
from datetime import datetime, timedelta
import eccodes
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import metpy.calc as mpcalc
from metpy.units import units
import numpy as np
import os
from scipy.ndimage import gaussian_filter
import time
import urllib.request


# =============================================================================
# eccodes pygrib-compatibility layer
# =============================================================================

class GribMessage:
    def __init__(self, raw):
        self._raw = raw
        Ni, Nj = raw['Ni'], raw['Nj']
        self.values = raw['values'].reshape(Nj, Ni)
        self._lats = raw['lats'].reshape(Nj, Ni)
        self._lons = raw['lons'].reshape(Nj, Ni)

    def latlons(self):
        return self._lats, self._lons


class GribFile:
    def __init__(self, messages):
        self._messages = messages

    def select(self, **kwargs):
        results = []
        for msg in self._messages:
            if all(msg._raw.get(k) == v for k, v in kwargs.items()):
                results.append(msg)
        if not results:
            avail = [(m._raw.get('name'), m._raw.get('shortName'),
                      m._raw.get('typeOfLevel'), m._raw.get('level'))
                     for m in self._messages]
            raise ValueError(f"No GRIB messages matching {kwargs}\nAvailable: {avail}")
        return results


CROP = {'lat_min': 25, 'lat_max': 55, 'lon_min': -120, 'lon_max': -70}


def open_grib(path, do_crop=True):
    messages = []
    crop_rows = crop_cols = None

    # Enable multi-field message support (NAM packs U/V in one message)
    eccodes.codes_grib_multi_support_on()

    with open(path, 'rb') as f:
        while True:
            msgid = eccodes.codes_grib_new_from_file(f)
            if msgid is None:
                break

            Ni = eccodes.codes_get(msgid, 'Ni')
            Nj = eccodes.codes_get(msgid, 'Nj')
            values = eccodes.codes_get_values(msgid).reshape(Nj, Ni)
            lats = eccodes.codes_get_array(msgid, 'latitudes').reshape(Nj, Ni)
            lons = eccodes.codes_get_array(msgid, 'longitudes').reshape(Nj, Ni)

            # Convert 0-360 lons to -180..180
            lons = np.where(lons > 180, lons - 360, lons)

            if do_crop:
                if crop_rows is None:
                    lat_col = lats[:, 0]
                    lon_row = lons[0, :]
                    row_mask = (lat_col >= CROP['lat_min']) & (lat_col <= CROP['lat_max'])
                    crop_rows = np.where(row_mask)[0]
                    col_mask = (lon_row >= CROP['lon_min']) & (lon_row <= CROP['lon_max'])
                    crop_cols = np.where(col_mask)[0]

                values = values[np.ix_(crop_rows, crop_cols)]
                lats = lats[np.ix_(crop_rows, crop_cols)]
                lons = lons[np.ix_(crop_rows, crop_cols)]

            raw = {
                'name':        eccodes.codes_get(msgid, 'name'),
                'shortName':   eccodes.codes_get(msgid, 'shortName'),
                'typeOfLevel': eccodes.codes_get(msgid, 'typeOfLevel'),
                'level':       eccodes.codes_get(msgid, 'level'),
                'Ni':          lons.shape[1],
                'Nj':          lons.shape[0],
                'values':      values.ravel(),
                'lats':        lats.ravel(),
                'lons':        lons.ravel(),
            }
            messages.append(GribMessage(raw))
            eccodes.codes_release(msgid)

    return GribFile(messages)


# =============================================================================
# Configuration
# =============================================================================

VALID_TIMES = [
    datetime(2026, 3, 15, 21),
    datetime(2026, 3, 16, 0),
    datetime(2026, 3, 16, 3),
]

GFS_CYCLES = [
    datetime(2026, 3, 12, 18),  # oldest
    datetime(2026, 3, 13, 0),
    datetime(2026, 3, 13, 6),
    datetime(2026, 3, 13, 12),  # newest
]

NAM_CYCLES = [
    datetime(2026, 3, 12, 18),  # oldest
    datetime(2026, 3, 13, 0),
    datetime(2026, 3, 13, 6),
    datetime(2026, 3, 13, 12),  # newest
]

# Which models to run: list of (model_name, cycles, max_fh)
MODELS = [
    ("GFS", GFS_CYCLES, 384),
    ("NAM", NAM_CYCLES, 84),
]

GFS_S3_BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
NAM_S3_BUCKET = "https://noaa-nam-pds.s3.amazonaws.com"
RESOLUTION = "0p25"  # 0.25 degree (GFS)

# Fields needed for blizzard diagnostics
NEEDED_FIELDS = [
    ("UGRD", "10 m above ground"),
    ("VGRD", "10 m above ground"),
    ("TMP", "2 m above ground"),
    ("TMP", "850 mb"),
    ("HGT", "500 mb"),
    ("CSNOW", "surface"),
    ("PRATE", "surface"),
]

# Map extent centered on Kansas City (-94.58, 39.10)
EXTENT = [-104, -85, 33, 46]

# County shapefile from the Prob of Good Synoptics project
SHAPEFILE_PATH = os.path.join(
    os.path.expanduser("~"),
    "OneDrive", "Desktop", "Prob of Good Synoptics", "GEFS",
    "County Shapefile", "countyl010g.shp"
)
try:
    reader = shpreader.Reader(SHAPEFILE_PATH)
    COUNTIES = cfeature.ShapelyFeature(list(reader.geometries()), ccrs.PlateCarree())
except Exception:  # cloud runner: Natural Earth US counties
    COUNTIES = cfeature.NaturalEarthFeature("cultural", "admin_2_counties", "10m")

POST_SMOOTH_KM = 150  # km – post-smooth for clean probability display

# Blizzard wind threshold
BLIZZARD_WIND_KTS = 30.5
BLIZZARD_WIND_MS = BLIZZARD_WIND_KTS * 0.514444  # ~15.69 m/s

# ---- cloud overrides (fetch-jobs blizzard.yml, 28 Nov 2026): BLZ_INIT=YYYYMMDDHH, BLZ_START/BLZ_END, BLZ_EXTENT=W,E,S,N
_e = os.environ.get
def _dt(s): return datetime.strptime(s, "%Y%m%d%H")
if _e("BLZ_EXTENT"):
    EXTENT = [float(x) for x in _e("BLZ_EXTENT").split(",")]
if _e("BLZ_START"):
    _t, VALID_TIMES = _dt(_e("BLZ_START")), []
    while _t <= _dt(_e("BLZ_END")):
        VALID_TIMES.append(_t); _t += timedelta(hours=3)
if _e("BLZ_GFS_CYCLES"):
    GFS_CYCLES = [_dt(x) for x in _e("BLZ_GFS_CYCLES").split(",")]
MODELS = [("GFS", GFS_CYCLES, 384)]  # NAM retired (3 Nov 2026)


# =============================================================================
# S3 Byte-Range Download
# =============================================================================

def build_gfs_s3_url(init_dt, fh):
    date_str = init_dt.strftime("%Y%m%d")
    hour = init_dt.hour
    return (
        f"{GFS_S3_BUCKET}/gfs.{date_str}/{hour:02d}/atmos/"
        f"gfs.t{hour:02d}z.pgrb2.{RESOLUTION}.f{fh:03d}"
    )


def build_nam_s3_url(init_dt, fh):
    date_str = init_dt.strftime("%Y%m%d")
    hour = init_dt.hour
    return (
        f"{NAM_S3_BUCKET}/nam.{date_str}/"
        f"nam.t{hour:02d}z.awphys{fh:02d}.tm00.grib2"
    )


def parse_idx(idx_text):
    entries = []
    for line in idx_text.strip().split("\n"):
        parts = line.split(":")
        if len(parts) >= 6:
            try:
                byte_offset = int(parts[1])
            except ValueError:
                continue
            var = parts[3]
            level = parts[4]
            forecast = parts[5]
            line_id = parts[0]  # can be "329" or "329.1" (sub-message)
            entries.append((line_id, byte_offset, var, level, forecast))
    return entries


def _find_byte_ranges(entries, needed_fields):
    """Find byte ranges for needed fields, handling sub-messages (e.g. 329.1/329.2 for U/V).
    When UGRD/VGRD share the same byte offset, downloading one gets both."""
    ranges = []
    seen_offsets = set()
    found_count = 0
    for var, level in needed_fields:
        for i, (line_id, offset, v, lv, fc) in enumerate(entries):
            if v == var and lv == level:
                found_count += 1
                if offset in seen_offsets:
                    break  # already queued (sub-message pair)
                # Find the next DIFFERENT byte offset to determine range end
                end_byte = ""
                for j in range(i + 1, len(entries)):
                    if entries[j][1] > offset:
                        end_byte = entries[j][1] - 1
                        break
                ranges.append((offset, end_byte, var, level))
                seen_offsets.add(offset)
                break
    return ranges, found_count


def download_subset(init_dt, fh, output_path, model="GFS"):
    """Download only the needed GRIB2 messages from S3 using byte-range requests."""
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        print(f"  Already cached: {output_path}")
        return len(NEEDED_FIELDS)

    if model == "NAM":
        base_url = build_nam_s3_url(init_dt, fh)
    else:
        base_url = build_gfs_s3_url(init_dt, fh)
    idx_url = base_url + ".idx"

    with urllib.request.urlopen(idx_url) as resp:
        idx_text = resp.read().decode("utf-8")
    entries = parse_idx(idx_text)

    ranges, found_count = _find_byte_ranges(entries, NEEDED_FIELDS)

    if found_count < len(NEEDED_FIELDS):
        print(f"  NOTE: Found {found_count}/{len(NEEDED_FIELDS)} fields ({len(ranges)} byte ranges)")

    with open(output_path, "wb") as out:
        for start, end, var, level in ranges:
            range_header = f"bytes={start}-{end}" if end != "" else f"bytes={start}-"
            req = urllib.request.Request(base_url, headers={"Range": range_header})
            with urllib.request.urlopen(req) as resp:
                out.write(resp.read())

    return len(ranges)


# =============================================================================
# Blizzard Scoring
# =============================================================================

def compute_wind_speed(u10, v10):
    """Compute 10m sustained wind speed in m/s."""
    return np.sqrt(u10**2 + v10**2)


def score_wind(wind_speed_ms):
    """Continuous wind score [0, 1].
    Ramps from 0 at 10 m/s (~19.4 kts) to 1 at 15.7 m/s (30.5 kts).
    """
    return np.clip(
        (wind_speed_ms - 10.0) / (BLIZZARD_WIND_MS - 10.0),
        0.0, 1.0
    )


def get_snow_flag(grbs, t850, t2m):
    """Get snow occurrence from CSNOW, with thermal-profile fallback."""
    # Try categorical snow field (multiple possible eccodes names)
    for selector in [
        {'shortName': 'csnow'},
        {'name': 'Categorical snow'},
        {'name': 'Categorical snow (yes=1; no=0)'},
    ]:
        try:
            return grbs.select(**selector)[0].values
        except ValueError:
            continue

    # Fallback: derive from thermal profile + precipitation rate
    print("  INFO: CSNOW not found, deriving from thermal profile + PRATE")
    try:
        prate = grbs.select(name="Precipitation rate")[0].values
    except ValueError:
        try:
            prate = grbs.select(shortName="prate")[0].values
        except ValueError:
            print("  WARNING: No PRATE either, using thermal-only snow flag")
            prate = np.ones_like(t850)  # assume precip everywhere as last resort

    # Snow if: 850mb T < 0°C AND 2m T < 2°C AND precipitation occurring
    return np.where(
        (t850 < 273.15) & (t2m < 275.15) & (prate > 0),
        1.0, 0.0
    )


def score_blizzard(wind_speed_ms, snow_flag):
    """Blizzard probability = wind score × snow flag.
    Both sustained high winds AND snow must be present.
    """
    wind = score_wind(wind_speed_ms)
    return wind * snow_flag


# =============================================================================
# Post-Smoothing
# =============================================================================

def post_smooth(field, lats, lons, length_km=POST_SMOOTH_KM):
    dx, dy = mpcalc.lat_lon_grid_deltas(lons, lats)
    L = length_km * 1e3 * units.meter
    nx = np.median((L / dx).magnitude)
    ny = np.median((L / dy).magnitude)
    return gaussian_filter(np.asarray(field, dtype=float), sigma=(ny, nx))


def percent_str(x):
    return str(int(x))


# =============================================================================
# Plotting
# =============================================================================

def plot_blizzard(target_dt, n_runs, run_labels, z_500_median, blizzard_probs,
                  wind_median, csnow_median, t2m_median, t850_median,
                  lats, lons, model="GFS"):
    """Generate main blizzard probability map and 6-panel diagnostic."""

    proj = ccrs.RotatedPole(
        pole_latitude=45, pole_longitude=83, central_rotated_longitude=-97
    )
    valid_str = target_dt.strftime('%Y-%m-%d %HZ')
    tag = f"{model}_{target_dt.strftime('%Y%m%d%H')}"

    os.makedirs("plots/blizzard_prob", exist_ok=True)
    os.makedirs("plots/diagnostics", exist_ok=True)

    def setup_ax(ax, title):
        ax.set_extent(EXTENT, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.STATES, linewidth=0.5, edgecolor="black", alpha=0.5)
        ax.add_feature(cfeature.BORDERS, linewidth=1, edgecolor="black")
        ax.add_feature(COUNTIES, facecolor='none', edgecolor='black', alpha=0.15)
        ax.add_feature(cfeature.COASTLINE, linewidth=1, edgecolor="black")
        ax.set_title(title, fontsize=11)

    # ================================================================
    # MAIN MAP: Blizzard Probability
    # ================================================================
    fig = plt.figure(figsize=(14, 11))
    ax = plt.axes(projection=proj)
    ax.set_extent(EXTENT, crs=ccrs.PlateCarree())

    # 500mb height contours for synoptic context
    cs = ax.contour(lons, lats, z_500_median / 10, range(420, 630, 6),
                    transform=ccrs.PlateCarree(), colors="black", alpha=0.25)
    ax.clabel(cs, cs.levels, fontsize=10)

    # Blizzard probability fill (blue-purple for winter weather)
    fill = ax.pcolormesh(lons, lats, 100 * blizzard_probs,
                         transform=ccrs.PlateCarree(),
                         shading="gouraud", cmap="BuPu", vmin=0, vmax=100)

    # Probability contours
    cs = ax.contour(lons, lats, 100 * blizzard_probs, [10, 25, 50, 75, 90],
                    transform=ccrs.PlateCarree(), colors="darkblue", alpha=1.0)
    ax.clabel(cs, cs.levels, fmt=percent_str, fontsize=10)

    plt.colorbar(fill, orientation="horizontal", pad=0.02, shrink=0.8)
    ax.add_feature(cfeature.STATES, linewidth=0.5, edgecolor="black", alpha=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=1, edgecolor="black")
    ax.add_feature(COUNTIES, facecolor='none', edgecolor='black', alpha=0.25)
    ax.add_feature(cfeature.COASTLINE, linewidth=1, edgecolor="black")

    composite_type = "Median Composite" if n_runs > 1 else "Single Run"
    ax.set_title(
        f"{model} {composite_type} \u2014 Valid {target_dt.strftime('%m-%d-%Y %HZ')}\n"
        f"Blizzard Conditions Index (uncalibrated, 0-100) (Sustained Wind >35mph + Snow)"
    )

    plt.tight_layout()
    plt.savefig(f"plots/blizzard_prob/{tag}.png", dpi=150)
    plt.close()
    print(f"  Main map saved to plots/blizzard_prob/{tag}.png")

    # ================================================================
    # DIAGNOSTIC PANEL (2×3)
    # ================================================================
    fig, axes = plt.subplots(2, 3, figsize=(24, 16),
                             subplot_kw={'projection': proj})

    # Panel 1: Blizzard Probability (compact)
    ax = axes[0, 0]
    setup_ax(ax, f"Blizzard Index ({n_runs} runs)")
    fill = ax.pcolormesh(lons, lats, 100 * blizzard_probs,
                         transform=ccrs.PlateCarree(),
                         shading="gouraud", cmap="BuPu", vmin=0, vmax=100)
    cs = ax.contour(lons, lats, 100 * blizzard_probs, [10, 25, 50, 75],
                    transform=ccrs.PlateCarree(), colors="darkblue", alpha=0.8)
    ax.clabel(cs, cs.levels, fmt=percent_str, fontsize=9)
    plt.colorbar(fill, ax=ax, orientation="horizontal", pad=0.02, shrink=0.8)

    # Panel 2: 10m Sustained Wind Speed [kts]
    ax = axes[0, 1]
    setup_ax(ax, "Median 10m Sustained Wind [kts]")
    wind_kts = wind_median / 0.514444
    fill = ax.pcolormesh(lons, lats, wind_kts, transform=ccrs.PlateCarree(),
                         shading="gouraud", cmap="YlOrRd", vmin=0, vmax=50)
    ax.contour(lons, lats, wind_kts, [BLIZZARD_WIND_KTS],
               transform=ccrs.PlateCarree(), colors="red", linewidths=2.5)
    plt.colorbar(fill, ax=ax, orientation="horizontal", pad=0.02, shrink=0.8)

    # Panel 3: Categorical Snow (median)
    ax = axes[0, 2]
    setup_ax(ax, "Median Categorical Snow (CSNOW)")
    fill = ax.pcolormesh(lons, lats, csnow_median, transform=ccrs.PlateCarree(),
                         shading="gouraud", cmap="Blues", vmin=0, vmax=1)
    ax.contour(lons, lats, csnow_median, [0.5],
               transform=ccrs.PlateCarree(), colors="blue", linewidths=2)
    plt.colorbar(fill, ax=ax, orientation="horizontal", pad=0.02, shrink=0.8)

    # Panel 4: 2m Temperature [°C]
    ax = axes[1, 0]
    setup_ax(ax, "Median 2m Temperature [\u00b0C]")
    t2m_C = t2m_median - 273.15
    fill = ax.pcolormesh(lons, lats, t2m_C, transform=ccrs.PlateCarree(),
                         shading="gouraud", cmap="RdBu_r", vmin=-20, vmax=20)
    ax.contour(lons, lats, t2m_C, [0],
               transform=ccrs.PlateCarree(), colors="black", linewidths=2)
    plt.colorbar(fill, ax=ax, orientation="horizontal", pad=0.02, shrink=0.8)

    # Panel 5: 850mb Temperature [°C]
    ax = axes[1, 1]
    setup_ax(ax, "Median 850mb Temperature [\u00b0C]")
    t850_C = t850_median - 273.15
    fill = ax.pcolormesh(lons, lats, t850_C, transform=ccrs.PlateCarree(),
                         shading="gouraud", cmap="RdBu_r", vmin=-25, vmax=15)
    ax.contour(lons, lats, t850_C, [-5, 0],
               transform=ccrs.PlateCarree(), colors="black", linewidths=1.5)
    plt.colorbar(fill, ax=ax, orientation="horizontal", pad=0.02, shrink=0.8)

    # Panel 6: 500mb Heights [dam]
    ax = axes[1, 2]
    setup_ax(ax, "Median 500mb Heights [dam]")
    fill = ax.pcolormesh(lons, lats, z_500_median / 10,
                         transform=ccrs.PlateCarree(),
                         shading="gouraud", cmap="viridis", vmin=510, vmax=590)
    cs = ax.contour(lons, lats, z_500_median / 10, range(510, 600, 6),
                    transform=ccrs.PlateCarree(), colors="black", linewidths=0.8)
    ax.clabel(cs, cs.levels, fontsize=8)
    plt.colorbar(fill, ax=ax, orientation="horizontal", pad=0.02, shrink=0.8)

    fig.suptitle(
        f"{model} Blizzard Diagnostics \u2014 Valid {valid_str}",
        fontsize=14, y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(f"plots/diagnostics/{tag}.png", dpi=150)
    plt.close()
    print(f"  Diagnostic panel saved to plots/diagnostics/{tag}.png")


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("plots", exist_ok=True)

    for model_name, model_cycles, max_fh in MODELS:
        data_dir = f"{model_name.lower()}-data"
        os.makedirs(data_dir, exist_ok=True)

        # NAM uses Lambert conformal grid — skip lat-lon crop
        do_crop = (model_name != "NAM")

        for target_dt in VALID_TIMES:

            print(f"\n{'='*60}")
            print(f"  {model_name} Blizzard Probability")
            print(f"  Target: {target_dt.strftime('%Y-%m-%d %HZ')}")
            print(f"  Criteria: Sustained wind > {BLIZZARD_WIND_KTS} kts + Snow")
            print(f"{'='*60}")

            # Build run list
            runs = []
            for c in model_cycles:
                fh = int((target_dt - c).total_seconds() / 3600)
                if 0 < fh <= max_fh and fh % 3 == 0:
                    runs.append((c, fh))

            print(f"\nWill process {len(runs)} {model_name} runs:")
            for init_dt, fh in runs:
                print(f"  {init_dt:%Y-%m-%d %H}Z  f{fh:03d}")

            # Collect fields from each run
            z_500_all = []
            wind_all = []
            csnow_all = []
            t2m_all = []
            t850_all = []
            blizzard_all = []
            run_labels = []
            lats = lons = None

            for i, (init_dt, fh) in enumerate(runs):
                label = f"{init_dt:%Y%m%d_%H}z_f{fh:03d}"
                output_path = f"{data_dir}/{label}.grib2"

                print(f"\n[{i+1}/{len(runs)}] {init_dt:%Y-%m-%d %H}Z f{fh:03d}...")
                start_t = time.time()

                # Download
                try:
                    n_fields = download_subset(init_dt, fh, output_path, model=model_name)
                    print(f"  Downloaded {n_fields} fields")
                except Exception as e:
                    print(f"  FAILED to download: {e}")
                    continue

                # Process
                print(f"  Computing blizzard diagnostics...")
                try:
                    grbs = open_grib(output_path, do_crop=do_crop)

                    # Grid reference from 500mb heights
                    z_grb = grbs.select(
                        name="Geopotential height",
                        typeOfLevel="isobaricInhPa", level=500
                    )[0]
                    if lats is None:
                        lats, lons = z_grb.latlons()

                    z_500 = z_grb.values

                    # 10m winds (GFS: "10 metre U/V", NAM: "U/V component" at heightAboveGround=10)
                    try:
                        u10 = grbs.select(name="10 metre U wind component")[0].values
                        v10 = grbs.select(name="10 metre V wind component")[0].values
                    except ValueError:
                        u10 = grbs.select(name="U component of wind", typeOfLevel="heightAboveGround", level=10)[0].values
                        v10 = grbs.select(name="V component of wind", typeOfLevel="heightAboveGround", level=10)[0].values
                    wind_speed = compute_wind_speed(u10, v10)

                    # Temperatures (GFS: "2 metre temperature", NAM: "Temperature" at heightAboveGround=2)
                    try:
                        t2m = grbs.select(name="2 metre temperature")[0].values
                    except ValueError:
                        t2m = grbs.select(name="Temperature", typeOfLevel="heightAboveGround", level=2)[0].values
                    t850 = grbs.select(
                        name="Temperature", typeOfLevel="isobaricInhPa", level=850
                    )[0].values

                    # Snow flag (CSNOW with thermal fallback)
                    csnow = get_snow_flag(grbs, t850, t2m)

                    # Score this run
                    blizzard_score = score_blizzard(wind_speed, csnow)

                    # Store
                    z_500_all.append(z_500)
                    wind_all.append(wind_speed)
                    csnow_all.append(csnow)
                    t2m_all.append(t2m)
                    t850_all.append(t850)
                    blizzard_all.append(blizzard_score)
                    run_labels.append(f"{init_dt:%H}Z f{fh:03d}")

                    elapsed = time.time() - start_t
                    max_wind_kts = wind_speed.max() / 0.514444
                    snow_pct = 100 * np.mean(csnow > 0)
                    max_blz = blizzard_score.max()
                    print(f"  Max wind: {max_wind_kts:.1f} kts | "
                          f"Snow coverage: {snow_pct:.1f}% | "
                          f"Max blizzard score: {max_blz:.2f} | "
                          f"({elapsed:.1f}s)")

                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f"  FAILED to compute: {e}")
                    continue

            if len(blizzard_all) == 0:
                print("\nERROR: No runs succeeded. Check data availability.")
                continue

            # ================================================================
            # Compute median across runs
            # ================================================================
            print(f"\n{'='*60}")
            n = len(blizzard_all)
            agg_label = "MEDIAN" if n > 1 else "SINGLE RUN"
            print(f"Computing {agg_label} from {n} run(s)...")

            z_500_median = np.median(np.stack(z_500_all, axis=0), axis=0)
            wind_median = np.median(np.stack(wind_all, axis=0), axis=0)
            csnow_median = np.median(np.stack(csnow_all, axis=0), axis=0)
            t2m_median = np.median(np.stack(t2m_all, axis=0), axis=0)
            t850_median = np.median(np.stack(t850_all, axis=0), axis=0)
            blizzard_raw = np.median(np.stack(blizzard_all, axis=0), axis=0)

            # Post-smooth for clean synoptic-scale display
            blizzard_probs = post_smooth(blizzard_raw, lats, lons)

            max_raw = 100 * blizzard_raw.max()
            max_smooth = 100 * blizzard_probs.max()
            print(f"Max blizzard probability: {max_raw:.1f}% (raw), {max_smooth:.1f}% (smoothed)")

            # Where is the max?
            max_idx = np.unravel_index(np.argmax(blizzard_probs), blizzard_probs.shape)
            max_lat = lats[max_idx]
            max_lon = lons[max_idx]
            print(f"Max location: {max_lat:.2f}N, {abs(max_lon):.2f}W")

            # Wind and snow stats at KC (39.10, -94.58)
            kc_lat, kc_lon = 39.10, -94.58
            dist = np.sqrt((lats - kc_lat)**2 + (lons - kc_lon)**2)
            kc_idx = np.unravel_index(np.argmin(dist), dist.shape)
            kc_wind = wind_median[kc_idx] / 0.514444
            kc_snow = csnow_median[kc_idx]
            kc_blz = 100 * blizzard_probs[kc_idx]
            kc_t2m = t2m_median[kc_idx] - 273.15
            print(f"\nKansas City ({kc_lat}N, {abs(kc_lon)}W):")
            print(f"  Wind: {kc_wind:.1f} kts")
            print(f"  CSNOW: {kc_snow:.1f}")
            print(f"  2m temp: {kc_t2m:.1f}\u00b0C")
            print(f"  Blizzard probability: {kc_blz:.1f}%")

            # ================================================================
            # Plot
            # ================================================================
            print("\nPlotting...")
            plot_blizzard(
                target_dt, len(blizzard_all), run_labels,
                z_500_median, blizzard_probs,
                wind_median, csnow_median, t2m_median, t850_median,
                lats, lons, model=model_name
            )
            print(f"\n  Done with {model_name} {target_dt.strftime('%Y-%m-%d %HZ')}!")

    print(f"\nAll plots saved to plots/")
