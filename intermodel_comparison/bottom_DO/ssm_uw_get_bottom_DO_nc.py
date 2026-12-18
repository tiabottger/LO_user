"""
Calculate bottom dissolved oxygen and hypoxic-layer thickness
from daily SSM/FVCOM-ICM output files.

Input dimensions:
    time, siglay, node
    time, siglev, node (interfaces are derived from siglev)

Output dimensions:
    time, local_node

The output retains the FVCOM mesh coordinates and
connectivity for spatial plotting.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# USER INPUTS
# ============================================================

year = 2014

input_dir = Path("/dat2/tbottger/SSM")

input_files = [
    input_dir / f"ssm_FVCOMICM_{day:05d}.nc"
    for day in range(1, 366)
]

out_dir = Path(
    f"/dat2/tbottger/SSM/bottom_DO/{year}"
)
out_dir.mkdir(parents=True, exist_ok=True)

# Dissolved oxygen thresholds (mg/L)
HYPOXIC_THRESHOLD = 2.0
ONE_MGL_THRESHOLD = 1.0
THREE_MGL_THRESHOLD = 3.0


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def add_metadata(ds):
    """Add descriptive metadata to the output dataset."""

    metadata = {
        "depth_bot": (
            "water column depth at mean sea level",
            "m",
        ),
        "DO_bot": (
            "dissolved oxygen concentration in bottom sigma layer",
            "mg/L",
        ),
        "thick_bot": (
            "thickness of bottom sigma layer",
            "m",
        ),
        "hyp_thick": (
            "water column thickness with DO <= 2 mg/L",
            "m",
        ),
        "one_mgL_thick": (
            "water column thickness with DO <= 1 mg/L",
            "m",
        ),
        "three_mgL_thick": (
            "water column thickness with DO <= 3 mg/L",
            "m",
        ),
    }

    for var_name, (long_name, units) in metadata.items():
        ds[var_name].attrs["long_name"] = long_name
        ds[var_name].attrs["units"] = units

    ds["depth_bot"].attrs["comment"] = (
        "Static bathymetric depth h; positive downward."
    )

    ds["x"].attrs["units"] = "m"
    ds["y"].attrs["units"] = "m"

    ds.attrs["description"] = (
        "SSM/FVCOM-ICM bottom dissolved oxygen and hypoxic "
        "thickness calculated from daily model output files."
    )
    ds.attrs["year"] = year
    ds.attrs["oxygen_units"] = "mg/L"
    ds.attrs["hypoxia_threshold_mgL"] = HYPOXIC_THRESHOLD

    return ds


# ============================================================
# PROCESS DATA
# ============================================================

print("Processing started...")
print(f"Input directory: {input_dir}")

# ------------------------------------------------------------
# Check input files
# ------------------------------------------------------------

missing_files = [
    fp for fp in input_files
    if not fp.exists()
]

if missing_files:
    raise FileNotFoundError(
        f"{len(missing_files)} daily files are missing. "
        f"First missing file: {missing_files[0]}"
    )

print(f"Found {len(input_files)} daily files.")

# ------------------------------------------------------------
# Read static grid data from first file
# ------------------------------------------------------------

with xr.open_dataset(input_files[0]) as ds_raw:

    h = ds_raw["h"].values.astype(float)

    siglay = ds_raw["siglay"].values.astype(float)
    siglev = ds_raw["siglev"].values.astype(float)

    x = ds_raw["x"].values
    y = ds_raw["y"].values

    # FVCOM connectivity is stored as (three, nele).
    # Convert to (elem, three) and change from 1-based
    # to 0-based indexing for Python.
    nv = (
        ds_raw["nv"].values.T.astype(np.int32) - 1
    )

    Nnode = len(h)
    Nlay = len(siglay)
    Nelem = nv.shape[0]

    print(f"Nodes: {Nnode}")
    print(f"Vertical layers: {Nlay}")
    print(f"Elements: {Nelem}")

# ------------------------------------------------------------
# Validate vertical coordinates
# ------------------------------------------------------------

if len(siglev) != Nlay + 1:
    raise ValueError(
        "Number of sigma interfaces must equal "
        "number of sigma layers + 1."
    )

# This script assumes sigma interfaces run from surface
# (approximately 0) to bottom (-1).
if not (
    np.all(np.diff(siglev) < 0)
    and np.isclose(siglev[0], 0, atol=1e-5)
    and np.isclose(siglev[-1], -1, atol=1e-5)
):
    raise ValueError(
        "Unexpected siglev ordering. Inspect siglev before "
        "calculating physical layer thicknesses."
    )

# ------------------------------------------------------------
# Read number of time records per day
# ------------------------------------------------------------

with xr.open_dataset(input_files[0]) as ds_raw:
    Ntime_day = ds_raw.sizes["time"]

Nt = len(input_files) * Ntime_day

print(f"Time records per day: {Ntime_day}")
print(f"Total time records: {Nt}")

# ------------------------------------------------------------
# Allocate output arrays
# ------------------------------------------------------------

DO_bot = np.full(
    (Nt, Nnode), np.nan, dtype=np.float32
)

thick_bot = np.full(
    (Nt, Nnode), np.nan, dtype=np.float32
)

hyp_thick = np.full(
    (Nt, Nnode), np.nan, dtype=np.float32
)

one_mgL_thick = np.full(
    (Nt, Nnode), np.nan, dtype=np.float32
)

three_mgL_thick = np.full(
    (Nt, Nnode), np.nan, dtype=np.float32
)

time_all = []

# ------------------------------------------------------------
# Calculate oxygen metrics
# ------------------------------------------------------------

print("Calculating vertical thicknesses and DO metrics...")

# Physical thickness of each sigma layer, expressed as
# a fraction of the total water-column depth.
sigma_thickness = np.abs(np.diff(siglev))

for day, input_fp in enumerate(input_files):

    print(
        f"Processing day {day + 1}/{len(input_files)}: "
        f"{input_fp.name}"
    )

    with xr.open_dataset(input_fp) as ds_raw:

        # ----------------------------------------------------
        # Read daily data
        # ----------------------------------------------------

        time = ds_raw["time"].values

        zeta_all = ds_raw["zeta"].values.astype(float)
        oxygen_all = ds_raw["DOXG"].values.astype(float)

        # ----------------------------------------------------
        # Validate daily dimensions
        # ----------------------------------------------------

        if oxygen_all.shape != (
            Ntime_day, Nlay, Nnode
        ):
            raise ValueError(
                f"Unexpected DOXG dimensions in {input_fp.name}: "
                f"{oxygen_all.shape}"
            )

        if zeta_all.shape != (Ntime_day, Nnode):
            raise ValueError(
                f"Unexpected zeta dimensions in {input_fp.name}: "
                f"{zeta_all.shape}"
            )

        # ----------------------------------------------------
        # Convert daily time values to datetime
        # ----------------------------------------------------

        # The daily files report time in seconds after midnight.
        day_start = np.datetime64(f"{year}-01-01") + np.timedelta64(
            day, "D"
        )

        time_datetime = (
            day_start
            + time.astype("timedelta64[s]")
        )

        time_all.extend(time_datetime)

        # ----------------------------------------------------
        # Process each time record
        # ----------------------------------------------------

        for t in range(Ntime_day):

            time_index = day * Ntime_day + t

            zeta = zeta_all[t, :]
            oxy = oxygen_all[t, :, :]

            # ------------------------------------------------
            # Calculate total water-column depth
            # ------------------------------------------------

            # Water-column depth = h + zeta
            water_depth = h + zeta

            # ------------------------------------------------
            # Calculate physical layer thicknesses
            # ------------------------------------------------

            # Physical layer thickness:
            #
            # dz = abs(diff(siglev)) * (h + zeta)
            #
            # Result shape: (siglay, node)

            dz = (
                sigma_thickness[:, None]
                * water_depth[None, :]
            )

            # ------------------------------------------------
            # Identify valid water columns
            # ------------------------------------------------

            valid_column = (
                np.isfinite(h)
                & np.isfinite(zeta)
                & np.isfinite(water_depth)
                & (h > 0)
                & (water_depth > 0)
            )

            valid_oxygen = np.isfinite(oxy)

            # ------------------------------------------------
            # Bottom-layer oxygen and thickness
            # ------------------------------------------------

            # Last sigma layer is nearest the seabed.
            DO_bot[time_index, :] = oxy[-1, :]

            thick_bot[time_index, :] = dz[-1, :]

            # ------------------------------------------------
            # Hypoxic and low-oxygen thickness
            # ------------------------------------------------

            # Missing oxygen values are not counted as hypoxic.
            # Columns without any valid oxygen are reset to NaN.

            hyp_thick[time_index, :] = np.sum(
                np.where(
                    valid_oxygen & (oxy <= HYPOXIC_THRESHOLD),
                    dz,
                    0.0,
                ),
                axis=0,
            )

            one_mgL_thick[time_index, :] = np.sum(
                np.where(
                    valid_oxygen & (oxy <= ONE_MGL_THRESHOLD),
                    dz,
                    0.0,
                ),
                axis=0,
            )

            three_mgL_thick[time_index, :] = np.sum(
                np.where(
                    valid_oxygen & (oxy <= THREE_MGL_THRESHOLD),
                    dz,
                    0.0,
                ),
                axis=0,
            )

            # ------------------------------------------------
            # Mask invalid columns
            # ------------------------------------------------

            invalid_column = (
                ~valid_column
                | ~np.any(valid_oxygen, axis=0)
            )

            for arr in (
                hyp_thick,
                one_mgL_thick,
                three_mgL_thick,
            ):
                arr[time_index, invalid_column] = np.nan

            DO_bot[time_index, ~valid_column] = np.nan
            thick_bot[time_index, ~valid_column] = np.nan

            # Also mask bottom DO where bottom oxygen is missing.
            DO_bot[time_index, ~np.isfinite(oxy[-1, :])] = np.nan

# ------------------------------------------------------------
# Assemble output dataset
# ------------------------------------------------------------

print("Assembling output dataset...")

coords = {
    "time": np.array(time_all),
    "local_node": np.arange(Nnode),
}

ds_out = xr.Dataset(
    data_vars={
        "depth_bot": (
            ("local_node",),
            h.astype(np.float32),
        ),
        "DO_bot": (
            ("time", "local_node"),
            DO_bot,
        ),
        "thick_bot": (
            ("time", "local_node"),
            thick_bot,
        ),
        "hyp_thick": (
            ("time", "local_node"),
            hyp_thick,
        ),
        "one_mgL_thick": (
            ("time", "local_node"),
            one_mgL_thick,
        ),
        "three_mgL_thick": (
            ("time", "local_node"),
            three_mgL_thick,
        ),
        "x": (
            ("local_node",),
            x,
        ),
        "y": (
            ("local_node",),
            y,
        ),
        "nv": (
            ("elem", "three"),
            nv,
        ),
    },
    coords={
        **coords,
        "elem": np.arange(Nelem),
        "three": np.arange(3),
    },
)

ds_out = add_metadata(ds_out)

# Preserve useful source metadata.
ds_out.attrs["source_directory"] = str(input_dir)
ds_out.attrs["source_files"] = (
    f"ssm_FVCOMICM_00001.nc through "
    f"ssm_FVCOMICM_{len(input_files):05d}.nc"
)

ds_out.attrs["vertical_coordinate"] = (
    "FVCOM sigma coordinates; physical layer thickness "
    "calculated from h, zeta, and siglev"
)

# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

output_fp = out_dir / (
    f"SSM_UW_{year}_bottom_DO_info.nc"
)

print(f"Saving: {output_fp}")

encoding = {
    name: {"zlib": True, "complevel": 4}
    for name in ds_out.data_vars
    if ds_out[name].dtype.kind == "f"
}

ds_out.to_netcdf(output_fp, encoding=encoding)

ds_out.close()

print("Done.")