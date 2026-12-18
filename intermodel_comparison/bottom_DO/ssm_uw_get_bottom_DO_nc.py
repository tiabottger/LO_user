
"""
Calculate bottom dissolved oxygen and hypoxic-layer thickness
from daily SSM/FVCOMICM NetCDF files.

Input:
    /dat2/tbottger/SSM/ssm_FVCOMICM_00001.nc
    ...
    /dat2/tbottger/SSM/ssm_FVCOMICM_00365.nc

Output:
    Annual dataset with dimensions (time, local_node).
"""

from pathlib import Path

import numpy as np
import xarray as xr
import pandas as pd


# ============================================================
# USER INPUTS
# ============================================================

year = 2014

input_dir = Path("/dat2/tbottger/SSM")

out_dir = Path(
    f"/dat2/tbottger/SSM/bottom_DO/{year}"
)
out_dir.mkdir(parents=True, exist_ok=True)

# Dissolved oxygen thresholds (mg/L)
HYPOXIC_THRESHOLD = 2.0
ONE_MGL_THRESHOLD = 1.0
THREE_MGL_THRESHOLD = 3.0

# Expected number of daily files
N_DAYS = 365


# ============================================================
# FIND INPUT FILES
# ============================================================

# Match daily files regardless of the exact FVCOM suffix.
files = sorted(
    input_dir.glob("ssm_FVCOMICM_*.nc")
)

if len(files) != N_DAYS:
    raise ValueError(
        f"Expected {N_DAYS} daily files, found {len(files)}. "
        "Check filenames and input directory."
    )

print(f"Found {len(files)} daily files.")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_variable(ds, possible_names):
    """Return the first matching variable from a list of names."""

    for name in possible_names:
        if name in ds:
            return ds[name].values

    raise KeyError(
        f"Could not find any of these variables: {possible_names}"
    )


def add_metadata(ds):

    metadata = {
        "depth_bot": (
            "water column depth at mean sea level", "m"
        ),
        "DO_bot": (
            "dissolved oxygen concentration in bottom sigma layer",
            "mg/L"
        ),
        "thick_bot": (
            "thickness of bottom sigma layer", "m"
        ),
        "hyp_thick": (
            "water column thickness with DO <= 2 mg/L", "m"
        ),
        "one_mgL_thick": (
            "water column thickness with DO <= 1 mg/L", "m"
        ),
        "three_mgL_thick": (
            "water column thickness with DO <= 3 mg/L", "m"
        ),
        "SA_bot": (
            "Absolute salinity in bottom sigma layer", "g/kg"
        ),
        "CT_bot": (
            "Conservative temperature in bottom sigma layer",
            "degrees C"
        ),
        "SA_surf": (
            "Absolute salinity in surface sigma layer", "g/kg"
        ),
        "CT_surf": (
            "Conservative temperature in surface sigma layer",
            "degrees C"
        ),
    }

    for var_name, (long_name, units) in metadata.items():
        ds[var_name].attrs["long_name"] = long_name
        ds[var_name].attrs["units"] = units

    ds.attrs["description"] = (
        "SSM/FVCOMICM bottom dissolved oxygen and "
        "hypoxic thickness calculated from daily files."
    )

    ds.attrs["year"] = year
    ds.attrs["oxygen_units"] = "mg/L"
    ds.attrs["hypoxia_threshold_mgL"] = HYPOXIC_THRESHOLD

    return ds


# ============================================================
# PROCESS DAILY FILES
# ============================================================

print("\nProcessing daily files...")

# Store daily results here
daily_results = []

# Static grid information
h = None
lon = None
lat = None
nv = None
local_node = None

original_node_index = None
original_elem_index = None

siglev = None

for day, input_fp in enumerate(files):

    if day % 30 == 0:
        print(f"Processing day {day + 1}/{N_DAYS}")

    with xr.open_dataset(input_fp) as ds_raw:

        # ----------------------------------------------------
        # Read variables
        # ----------------------------------------------------

        time = ds_raw["time"].values

        h_day = get_variable(ds_raw, ["h"]).astype(float)

        zeta = get_variable(ds_raw, ["zeta"]).astype(float)

        oxygen = get_variable(
            ds_raw, ["DOXG", "oxygen", "DO"]
        ).astype(float)

        salinity = get_variable(
            ds_raw, ["salinity"]
        ).astype(float)

        temperature = get_variable(
            ds_raw, ["temp"]
        ).astype(float)

        siglev_day = get_variable(
            ds_raw, ["siglev"]
        ).astype(float)

        lon_day = get_variable(ds_raw, ["lon"])
        lat_day = get_variable(ds_raw, ["lat"])
        nv_day = get_variable(ds_raw, ["nv"])

        # ----------------------------------------------------
        # Save static grid information from first file
        # ----------------------------------------------------

        if day == 0:

            h = h_day.copy()
            lon = lon_day.copy()
            lat = lat_day.copy()
            nv = nv_day.copy()
            siglev = siglev_day.copy()

            local_node = (
                ds_raw["local_node"].values.copy()
                if "local_node" in ds_raw
                else np.arange(len(h))
            )

            original_node_index = (
                ds_raw["original_node_index"].values.copy()
                if "original_node_index" in ds_raw
                else local_node.copy()
            )

            original_elem_index = (
                ds_raw["original_elem_index"].values.copy()
                if "original_elem_index" in ds_raw
                else np.arange(nv.shape[0])
            )

            Nnode = len(h)
            Nlay = oxygen.shape[1]

            print(f"Nodes: {Nnode}")
            print(f"Layers: {Nlay}")
            print(f"Elements: {nv.shape[0]}")

            # Check sigma coordinate ordering
            assert (
                np.all(np.diff(siglev) < 0)
                and np.isclose(siglev[0], 0, atol=1e-5)
                and np.isclose(siglev[-1], -1, atol=1e-5)
            ), "Unexpected siglev ordering."

        else:

            # Make sure grid is identical between files
            assert np.array_equal(h, h_day), (
                f"Bathymetry changed in {input_fp.name}"
            )

            assert np.array_equal(siglev, siglev_day), (
                f"Sigma coordinates changed in {input_fp.name}"
            )

            assert np.array_equal(nv, nv_day), (
                f"Mesh connectivity changed in {input_fp.name}"
            )

        # ----------------------------------------------------
        # Determine dimensions
        # ----------------------------------------------------

        Nt = len(time)

        assert oxygen.shape == (Nt, Nlay, Nnode)
        assert zeta.shape == (Nt, Nnode)

        # ----------------------------------------------------
        # Allocate daily arrays
        # ----------------------------------------------------

        DO_bot = np.full((Nt, Nnode), np.nan)
        thick_bot = np.full((Nt, Nnode), np.nan)

        hyp_thick = np.full((Nt, Nnode), np.nan)
        one_mgL_thick = np.full((Nt, Nnode), np.nan)
        three_mgL_thick = np.full((Nt, Nnode), np.nan)

        SA_bot = np.full((Nt, Nnode), np.nan)
        CT_bot = np.full((Nt, Nnode), np.nan)

        SA_surf = np.full((Nt, Nnode), np.nan)
        CT_surf = np.full((Nt, Nnode), np.nan)

        # ----------------------------------------------------
        # Calculate vertical thicknesses and DO metrics
        # ----------------------------------------------------

        for t in range(Nt):

            zeta_t = zeta[t, :]
            oxy = oxygen[t, :, :]

            sal = salinity[t, :, :]
            temp = temperature[t, :, :]

            # Physical FVCOM interfaces
            z_w = (
                zeta_t[None, :]
                + siglev[:, None]
                * (h[None, :] + zeta_t[None, :])
            )

            # Physical layer thickness
            dz = np.abs(np.diff(z_w, axis=0))

            # Valid water columns
            valid_column = (
                np.isfinite(h)
                & np.isfinite(zeta_t)
                & (h > 0)
                & ((h + zeta_t) > 0)
            )

            valid_oxygen = np.isfinite(oxy)

            # Bottom layer
            DO_bot[t, :] = oxy[-1, :]
            SA_bot[t, :] = sal[-1, :]
            CT_bot[t, :] = temp[-1, :]

            thick_bot[t, :] = dz[-1, :]

            # Surface layer
            SA_surf[t, :] = sal[0, :]
            CT_surf[t, :] = temp[0, :]

            # Hypoxic thickness
            hyp_thick[t, :] = np.sum(
                np.where(
                    valid_oxygen & (oxy <= HYPOXIC_THRESHOLD),
                    dz,
                    0.0
                ),
                axis=0
            )

            one_mgL_thick[t, :] = np.sum(
                np.where(
                    valid_oxygen & (oxy <= ONE_MGL_THRESHOLD),
                    dz,
                    0.0
                ),
                axis=0
            )

            three_mgL_thick[t, :] = np.sum(
                np.where(
                    valid_oxygen & (oxy <= THREE_MGL_THRESHOLD),
                    dz,
                    0.0
                ),
                axis=0
            )

            # Invalid columns
            invalid_column = (
                ~valid_column
                | ~np.any(valid_oxygen, axis=0)
            )

            for arr in (
                hyp_thick,
                one_mgL_thick,
                three_mgL_thick
            ):
                arr[t, invalid_column] = np.nan

            for arr in (
                DO_bot,
                thick_bot,
                SA_bot,
                CT_bot,
                SA_surf,
                CT_surf
            ):
                arr[t, ~valid_column] = np.nan

        # ----------------------------------------------------
        # Assemble daily dataset
        # ----------------------------------------------------

        ds_day = xr.Dataset(
            data_vars={
                "DO_bot": (
                    ("time", "local_node"), DO_bot
                ),
                "thick_bot": (
                    ("time", "local_node"), thick_bot
                ),
                "hyp_thick": (
                    ("time", "local_node"), hyp_thick
                ),
                "one_mgL_thick": (
                    ("time", "local_node"), one_mgL_thick
                ),
                "three_mgL_thick": (
                    ("time", "local_node"), three_mgL_thick
                ),
                "SA_bot": (
                    ("time", "local_node"), SA_bot
                ),
                "CT_bot": (
                    ("time", "local_node"), CT_bot
                ),
                "SA_surf": (
                    ("time", "local_node"), SA_surf
                ),
                "CT_surf": (
                    ("time", "local_node"), CT_surf
                ),
            },
            coords={
                "time": time,
                "local_node": local_node
            }
        )

        daily_results.append(ds_day)

# ============================================================
# COMBINE ALL DAYS
# ============================================================

print("\nCombining daily datasets...")

ds_out = xr.concat(
    daily_results,
    dim="time"
)

# Sort chronologically
ds_out = ds_out.sortby("time")

# Add static grid variables
ds_out["depth_bot"] = (
    ("local_node",), h
)

ds_out["lon"] = (
    ("local_node",), lon
)

ds_out["lat"] = (
    ("local_node",), lat
)

ds_out["nv"] = (
    ("elem", "three"), nv
)

ds_out["original_node_index"] = (
    ("local_node",), original_node_index
)

ds_out["original_elem_index"] = (
    ("elem",), original_elem_index
)

ds_out = ds_out.assign_coords(
    elem=np.arange(nv.shape[0]),
    three=np.arange(3)
)

# Add metadata
ds_out = add_metadata(ds_out)

ds_out.attrs["source_directory"] = str(input_dir)
ds_out.attrs["source_file_count"] = len(files)
ds_out.attrs["vertical_coordinate"] = (
    "FVCOM sigma coordinates; physical interfaces calculated "
    "from h, zeta, and siglev."
)

# ============================================================
# SAVE
# ============================================================

output_fp = out_dir / (
    f"SSM_UW_{year}_pugetsound_bottom_DO_info.nc"
)

print(f"\nSaving: {output_fp}")

encoding = {
    name: {"zlib": True, "complevel": 4}
    for name in ds_out.data_vars
    if ds_out[name].dtype.kind == "f"
}

ds_out.to_netcdf(
    output_fp,
    encoding=encoding
)

ds_out.close()

for ds_day in daily_results:
    ds_day.close()

print("\nDone!")
print(f"Output: {output_fp}")
