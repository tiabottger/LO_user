
'''
SSM WQM local box extraction

SSM data:
    /dat2/tbottger/SSM/
    SSM data shared from Mack Henry and Mike Brett 

SSM grid:
    EPSG:26910 (NAD83 / UTM Zone 10N)

Reads local daily FVCOM NetCDF files, extracts the Puget Sound
bounding box, and calculates daily averages across the hourly
records in each file.
'''

import os
import numpy as np
import pandas as pd
import xarray as xr

from pyproj import Transformer
from lo_tools import Lfun

from pathlib import Path

Ldir = Lfun.Lstart()

# ============================================================
# USER SETTINGS
# ============================================================

year = 2014

# Input directory containing daily SSM files
input_dir = Path("/dat2/tbottger/SSM")

# Box extent
# [-123.29, -122.1, 46.95, 48.93]
# Puget Sound DO region from job_definitions in LO_user/extract/box

lon0, lon1 = -123.29, -122.1
lat0, lat1 = 46.95, 48.93

# ============================================================
# CONFIGURATION
# ============================================================

output_dir = (
    f"/dat2/tbottger/SSM/"
    f"ssm_box/{year}"
)

os.makedirs(output_dir, exist_ok=True)

output_file = os.path.join(
    output_dir,
    f"SSM_UW_{year}_box_subset.nc",
)

# Number of daily files
days_in_year = 366 if pd.Timestamp(year, 12, 31).dayofyear == 366 else 365

# ============================================================
# VARIABLES TO EXTRACT
# ============================================================

variables_to_extract = [
    "salinity",
    "temp",
    "CCHL1",
    "B1",
    "B2",
    "DOXG",
    "NH4",
    "NO3",
    "PO4",
    "TDIC",
    "TALK",
    "pH",
    "pCO2",
    "zeta",
    "depth",
]

# ============================================================
# READ GRID METADATA
# ============================================================

grid_file = input_dir / "ssm_FVCOMICM_00001.nc"

print(f"Reading grid metadata: {grid_file}")

with xr.open_dataset(grid_file) as ds_grid:

    x = ds_grid["x"].values.copy()
    y = ds_grid["y"].values.copy()
    h = ds_grid["h"].values.copy()

    # FVCOM connectivity
    # Typically (three, nele), with node indices starting at 1.
    nv = ds_grid["nv"].values.copy()

    # Identify connectivity orientation.
    if nv.shape[0] == 3:
        nv = nv.T
    elif nv.shape[1] != 3:
        raise ValueError(
            f"Unexpected connectivity shape: {nv.shape}"
        )

    # Convert UTM Zone 10N coordinates to lon/lat.
    transformer = Transformer.from_crs(
        "EPSG:26910",
        "EPSG:4326",
        always_xy=True,
    )

    lon, lat = transformer.transform(x, y)

    # Convert 1-based FVCOM node indices to 0-based indices.
    nv0 = np.rint(nv).astype(np.int64) - 1

    # Check connectivity indices.
    if nv0.min() < 0 or nv0.max() >= len(x):
        raise ValueError("FVCOM connectivity contains invalid node indices.")

    # Identify nodes inside the requested box.
    node_inside = (
        (lon >= lon0) & (lon <= lon1) &
        (lat >= lat0) & (lat <= lat1)
    )

    node_indices = np.flatnonzero(node_inside)

    # Select elements with all three nodes inside the box.
    elem_inside = np.all(
        node_inside[nv0],
        axis=1
    )

    elem_indices = np.flatnonzero(elem_inside)

    # Remap original node indices to local subset indices.
    old_to_new = np.full(len(x), -1, dtype=np.int64)
    old_to_new[node_indices] = np.arange(len(node_indices))

    nv_subset = old_to_new[nv0[elem_indices]]

    assert np.all(nv_subset >= 0)
    assert nv_subset.max() < len(node_indices)

    print(f"Nodes inside geographic box: {node_inside.sum():,}")
    print(f"Selected nodes: {len(node_indices):,}")
    print(f"Selected elements: {len(elem_indices):,}")

# ============================================================
# INSPECT FILE STRUCTURE
# ============================================================

# with xr.open_dataset(grid_file) as ds:
#
#     print("Dimensions:")
#     print(ds.sizes)
#
#     print("\nVariables:")
#     for name, var in ds.variables.items():
#         print(
#             f"{name:20s} "
#             f"dimensions={var.dims}, "
#             f"shape={var.shape}, "
#             f"dtype={var.dtype}"
#         )

# ============================================================
# SAVE STATIC MESH INFORMATION
# ============================================================

mesh_ds = xr.Dataset(
    coords={
        "local_node": np.arange(len(node_indices)),
        "elem": np.arange(len(elem_indices)),
        "three": np.arange(3),
    },
    data_vars={
        "lon": (
            "local_node",
            lon[node_indices],
        ),
        "lat": (
            "local_node",
            lat[node_indices],
        ),
        "h": (
            "local_node",
            h[node_indices],
        ),
        "nv": (
            ("elem", "three"),
            nv_subset.astype(np.int32),
        ),
        "original_node_index": (
            "local_node",
            node_indices.astype(np.int32),
        ),
        "original_elem_index": (
            "elem",
            elem_indices.astype(np.int32),
        ),
    },
    attrs={
        "description": "SSM FVCOM regional box extraction",
        "year": year,
        "bbox": f"{lon0}, {lon1}, {lat0}, {lat1}",
    },
)

# ============================================================
# LOOP THROUGH DAILY FILES, DAILY AVERAGE
# ============================================================

daily_datasets = []

for day in range(1, days_in_year + 1):

    filename = f"ssm_FVCOMICM_{day:05d}.nc"
    file_path = input_dir / filename

    print(f"Processing {day}/{days_in_year}: {filename}")

    if not file_path.exists():
        raise FileNotFoundError(
            f"Daily SSM file not found: {file_path}"
        )

    with xr.open_dataset(file_path) as ds:

        # ----------------------------------------------------
        # INSPECT TIME
        # ----------------------------------------------------

        time = ds["time"].values

        if day == 1:
            print("Number of records per day:", len(time))
            print("First day's time values:", time[:5])
            print("First day's last time:", time[-1])

        data_vars = {}

        # ----------------------------------------------------
        # EXTRACT AND DAILY-AVERAGE VARIABLES
        # ----------------------------------------------------

        for name in variables_to_extract:

            if name not in ds.variables:
                print(f"  Skipping missing variable: {name}")
                continue

            var = ds[name]
            dims = var.dims

            # Only extract variables defined on nodes.
            if "node" not in dims:
                continue

            if "time" not in dims:
                print(f"  Skipping {name}: no time dimension")
                continue

            # Read variable.
            arr = var.values.copy()

            # Subset selected nodes.
            node_axis = dims.index("node")

            arr = np.take(
                arr,
                node_indices,
                axis=node_axis,
            )

            # Average across hourly records.
            time_axis = dims.index("time")

            arr_daily = np.nanmean(
                arr,
                axis=time_axis,
            )

            # Remove time dimension and rename node dimension.
            out_dims = tuple(
                "local_node" if d == "node" else d
                for d in dims
                if d != "time"
            )

            data_vars[name] = (
                out_dims,
                arr_daily,
            )

        # ----------------------------------------------------
        # DAILY TIME COORDINATE
        # ----------------------------------------------------

        # Use midnight to label each daily mean.
        day_timestamp = np.datetime64(
            pd.Timestamp(year, 1, 1) +
            pd.Timedelta(days=day - 1),
            "ns",
        )

        coords = {
            "time": [day_timestamp],
            "local_node": np.arange(len(node_indices)),
        }

        # Preserve sigma coordinates.
        if "siglay" in ds.variables:
            coords["siglay"] = ds["siglay"].values.copy()

        if "siglev" in ds.variables:
            coords["siglev"] = ds["siglev"].values.copy()

        # ----------------------------------------------------
        # CREATE DAILY DATASET
        # ----------------------------------------------------

        daily_ds = xr.Dataset(
            data_vars={
                name: (
                    ("time",) + dims,
                    np.expand_dims(values, axis=0),
                )
                for name, (dims, values) in data_vars.items()
            },
            coords=coords,
        )

        daily_datasets.append(daily_ds)

# ============================================================
# COMBINE DAILY DATA
# ============================================================

annual_ds = xr.concat(
    daily_datasets,
    dim="time",
)

# Add static mesh fields.
annual_ds = xr.merge(
    [annual_ds, mesh_ds],
    compat="override",
)

# ============================================================
# CHECK OUTPUT
# ============================================================

print("\nOutput dimensions:")
print(dict(annual_ds.sizes))

print("\nTime length:")
print(annual_ds.sizes["time"])

print("\nVariables:")
print(list(annual_ds.data_vars))

if "DOXG" in annual_ds:
    print("\nDOXG shape:")
    print(annual_ds["DOXG"].shape)

annual_ds.attrs.update(mesh_ds.attrs)

# ============================================================
# SAVE NETCDF
# ============================================================

annual_ds.to_netcdf(output_file)

print("\nExtraction complete.")
print(f"Output: {output_file}")

print(annual_ds)
