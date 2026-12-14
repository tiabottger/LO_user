"""
This script compares bottom bathymetry for LiveOcean and SSC,
reading netCDF files from LO_output/intermodel_comparison/bottom_DO

This script searches for yearly box extractions in LO_output, for the
region "pugetsoundDO"
"""

# import things
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.stats import triang
import xarray as xr
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from scipy.spatial import cKDTree
from lo_tools import Lfun
from lo_tools import plotting_functions as pfun
from pyproj import Transformer
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from shapely.prepared import prep

import cmocean

import sys
from pathlib import Path
pth = Path(__file__).absolute().parent.parent.parent / 'LO' / 'pgrid'
if str(pth) not in sys.path:
    sys.path.append(str(pth))

Ldir = Lfun.Lstart()

# ============================================================
# USER INPUTS
# ============================================================

region = 'pugetsoundDO'
year = '2014'

in_dir = Ldir['LOo'] / 'intermodel_comparison' / 'bottom_DO'


# ============================================================
# LOAD DATA
# ============================================================

# READ MODEL OUTPUT
ds_LO = xr.open_dataset(
    in_dir / 'cas7_t1_x11ab_pugetsound_2014_bottom_DO_info.nc'
)
ds_SSC = xr.open_dataset(
    in_dir / 'SSC_2014_pugetsound_bottom_DO_info.nc'
)
ds_SSM= xr.open_dataset(
    in_dir / 'SSM_2014_pugetsound_bottom_DO_info.nc'
)

# READ Puget Sound BASIN MASK
basin_mask_ds = xr.open_dataset(
    Ldir['LOu'] /
    'obsmod' /
    'basin_masks_from_pugetsoundDObox.nc'
)
mask_ps = basin_mask_ds['mask_pugetsound'].values

# LIVE OCEAN GRID
grid_fn = Path('../../../LO_data/grids/cas7/grid.nc')
grid_ds = xr.open_dataset(grid_fn)

lon_LO = grid_ds['lon_rho'].values
lat_LO = grid_ds['lat_rho'].values
mask_rho = grid_ds['mask_rho'].values

# ============================================================
# LOAD NOAA DEM
# ============================================================

# NOAA bathymetry
noaa_file = Ldir['LOu'] / 'intermodel_comparison'/ 'puget_sound_p290_30m_DEM_NOAA.nc'

ds_NOAA = xr.open_dataset(noaa_file)

# Extract NOAA elevation
elev_NOAA = ds_NOAA['Band1'].values.copy()

# Mask NoData
fill_value = ds_NOAA['Band1'].encoding['_FillValue']
elev_NOAA[elev_NOAA == fill_value] = np.nan

# Convert elevation to positive-down depth
depth_NOAA = -elev_NOAA

# ============================================================
# GET CELL AREA FROM ORIGINAL LIVE OCEAN BOX FILE
# ============================================================

# get grid cell area from one of the original box files
fp_grid = Ldir['LOo'] / 'extract' / 'cas7_t1_x11ab' / 'box' / (region + '_2014.01.01_2014.12.31.nc')
box_ds = xr.open_dataset(fp_grid)

DX = box_ds.pm.values ** -1
DY = box_ds.pn.values ** -1
DA = DX * DY * 1e-6  # m2 to km2

# optional: mask out land if mask_rho exists
if 'mask_rho' in box_ds:
    mask_rho = box_ds['mask_rho'].values
else:
    mask_rho = np.ones_like(DA)

DA = DA * mask_rho
DA_ps = DA * mask_ps  # mask out non-Puget Sound areas

# Coordinates must match the bottom_DO / Puget Sound box grid
lon_LO = box_ds['lon_rho'].values
lat_LO = box_ds['lat_rho'].values

# ============================================================
# SSC GRID
# ============================================================

lon_SSC = ds_SSC['nav_lon'].values
lat_SSC = ds_SSC['nav_lat'].values

# ============================================================
# SSM GRID
# ============================================================

lon_SSM = ds_SSM['lon'].values
lat_SSM = ds_SSM['lat'].values

# ============================================================
# SSM MESH FOOTPRINT
# ============================================================

nv = ds_SSM['nv'].values.copy()

# Check whether connectivity is zero-based or one-based
if nv.min() == 0 and nv.max() < len(lon_SSM):
    triangles = nv.copy()

elif nv.min() >= 1 and nv.max() <= len(lon_SSM):
    triangles = nv - 1

else:
    raise ValueError('Cannot safely infer connectivity indexing')

# Construct triangular polygons separately
SSM_polygons = []

for nodes in triangles:

    triangle_lon = lon_SSM[nodes]
    triangle_lat = lat_SSM[nodes]

    if (
        np.all(np.isfinite(triangle_lon)) and
        np.all(np.isfinite(triangle_lat))
    ):
        SSM_polygons.append(
            Polygon(zip(triangle_lon, triangle_lat))
        )

# Combine triangles into one mesh footprint
SSM_footprint = unary_union(SSM_polygons)

# Prepare geometry for efficient point-in-polygon testing
SSM_footprint_prepared = prep(SSM_footprint)

def node_to_element(values, triangles):
    """
    Convert node-based data to element averages.

    Supports:
        (node,) -> (element,)
        (time, node) -> (time, element)
    """
    if values.ndim == 1:
        return np.nanmean(values[triangles], axis=1)

    return np.nanmean(values[:, triangles], axis=2)

# ============================================================
# MAP Puget Sound MASK ONTO SSC GRID
# ============================================================

mask_lon = basin_mask_ds['lon_rho'].values
mask_lat = basin_mask_ds['lat_rho'].values

grid_points = np.column_stack((
    mask_lon.ravel(),
    mask_lat.ravel()
))

valid_grid = (
    np.isfinite(grid_points[:, 0]) &
    np.isfinite(grid_points[:, 1])
)

tree = cKDTree(grid_points[valid_grid])

ssc_points = np.column_stack((
    lon_SSC.ravel(),
    lat_SSC.ravel()
))

_, nearest_index = tree.query(ssc_points)

valid_flat_indices = np.flatnonzero(valid_grid)

nearest_flat_index = valid_flat_indices[nearest_index]

eta_index, xi_index = np.unravel_index(
    nearest_flat_index,
    mask_lon.shape
)

mask_ps_SSC = (
    mask_ps[eta_index, xi_index] == 1
).reshape(lon_SSC.shape)

# ============================================================
# MAP Puget Sound MASK ONTO SSM GRID
# ============================================================

mask_points = np.column_stack((
    mask_lon.ravel(),
    mask_lat.ravel()
))

valid_mask_points = (
    np.isfinite(mask_points).all(axis=1)
)

tree = cKDTree(mask_points[valid_mask_points])

ssm_points = np.column_stack((lon_SSM, lat_SSM))
_, nearest = tree.query(ssm_points)

valid_flat = np.flatnonzero(valid_mask_points)
nearest_flat = valid_flat[nearest]

mask_j, mask_i = np.unravel_index(
    nearest_flat, mask_lon.shape
)

mask_node_SSM_ps = mask_ps[mask_j, mask_i] == 1

# Classify an element as Puget Sound if at least two of
# its three vertices fall within the Puget Sound mask.
mask_elem_SSM_ps = (
    mask_node_SSM_ps[triangles].sum(axis=1) >= 2
)

triang = mtri.Triangulation(
    lon_SSM, lat_SSM, triangles=triangles
)

# Mask triangles outside Puget Sound
triang.set_mask(~mask_elem_SSM_ps)

# ============================================================
# BATHYMETRY — BOTTOM DEPTH
# ============================================================

depth_LO = ds_LO['depth_bot'].values
depth_SSC = ds_SSC['depth_bot'].values
depth_SSM = ds_SSM['depth_bot'].values

depth_elem_SSM = node_to_element(
    depth_SSM,
    triangles
)

# Apply Puget Sound masks
depth_LO_plot = np.where(mask_ps == 1, depth_LO, np.nan)
depth_SSC_plot = np.where(mask_ps_SSC, depth_SSC, np.nan)

depth_SSM_plot = np.where(
    mask_elem_SSM_ps,
    depth_elem_SSM,
    np.nan
)

# Common color scale
depth_min = np.nanmin([
    np.nanmin(depth_LO_plot),
    np.nanmin(depth_SSC_plot),
    np.nanmin(depth_SSM_plot)
])

depth_max = np.nanmax([
    np.nanmax(depth_LO_plot),
    np.nanmax(depth_SSC_plot),
    np.nanmax(depth_SSM_plot)
])

print("LiveOcean depth range:", np.nanmin(depth_LO_plot),
      np.nanmax(depth_LO_plot))

print("SalishSeaCast depth range:", np.nanmin(depth_SSC_plot),
      np.nanmax(depth_SSC_plot))

print("Salish Sea Model depth range:", np.nanmin(depth_SSM_plot),
      np.nanmax(depth_SSM_plot))

print(
    f'NOAA depth range: '
    f'{np.nanmin(depth_NOAA):.2f} to '
    f'{np.nanmax(depth_NOAA):.2f} m'
)

# ============================================================
# PLOT BATHYMETRY
# ============================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 6),
    constrained_layout=True
)

# ------------------------------------------------------------
# LiveOcean
# ------------------------------------------------------------

pcm1 = axes[0].pcolormesh(
    lon_LO,
    lat_LO,
    depth_LO_plot,
    shading='auto',
    cmap=cmocean.cm.deep,
    vmin=depth_min,
    vmax=depth_max
)

axes[0].set_title('LiveOcean')
axes[0].set_xlabel('Longitude')
axes[0].set_ylabel('Latitude')

# ------------------------------------------------------------
# SalishSeaCast
# ------------------------------------------------------------

pcm2 = axes[1].pcolormesh(
    lon_SSC,
    lat_SSC,
    depth_SSC_plot,
    shading='auto',
    cmap=cmocean.cm.deep,
    vmin=depth_min,
    vmax=depth_max
)

axes[1].set_title('SalishSeaCast')
axes[1].set_xlabel('Longitude')
axes[1].set_ylabel('Latitude')

# ------------------------------------------------------------
# Salish Sea Model
# ------------------------------------------------------------

pcm3 = axes[2].tripcolor(
    triang,
    facecolors=depth_SSM_plot,
    shading='flat',
    cmap=cmocean.cm.deep,
    vmin=depth_min,
    vmax=depth_max
)

axes[2].set_title('Salish Sea Model')
axes[2].set_xlabel('Longitude')
axes[2].set_ylabel('Latitude')

# ------------------------------------------------------------
# Shared colorbar
# ------------------------------------------------------------

cbar = fig.colorbar(
    pcm3,
    ax=axes,
    shrink=0.85,
    pad=0.02
)

cbar.set_label('Bottom depth (m)')

# ------------------------------------------------------------
# MAP EXTENT — PUGET SOUND ONLY
# ------------------------------------------------------------

ps_lon = mask_lon[mask_ps == 1]
ps_lat = mask_lat[mask_ps == 1]

lon_min = np.nanmin(ps_lon)
lon_max = np.nanmax(ps_lon)
lat_min = np.nanmin(ps_lat)
lat_max = np.nanmax(ps_lat)

lon_pad = 0.02
lat_pad = 0.02

for ax in axes.flat:
    ax.set_xlim(
        lon_min - lon_pad,
        lon_max + lon_pad
    )
    ax.set_ylim(
        lat_min - lat_pad,
        lat_max + lat_pad
    )
    
# Dark grey background
fig.patch.set_facecolor('0.35')

for ax in axes:
    ax.set_facecolor('0.35')

plt.savefig(
    'bathymetry_bottom_depth_comparison.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()
print('Figure saved to:', Path('bathymetry_bottom_depth_comparison.png').resolve())

# ============================================================
# MAP SSC BATHYMETRY ONTO LIVE OCEAN GRID
# ============================================================

ssc_points = np.column_stack((
    lon_SSC.ravel(),
    lat_SSC.ravel()
))

valid_ssc = (
    np.isfinite(ssc_points[:, 0]) &
    np.isfinite(ssc_points[:, 1])
)

tree_SSC = cKDTree(ssc_points[valid_ssc])

lo_points = np.column_stack((
    lon_LO.ravel(),
    lat_LO.ravel()
))

# Find nearest SSC cell for every LO cell
distance_to_SSC, nearest_index = tree_SSC.query(lo_points)

valid_flat_indices = np.flatnonzero(valid_ssc)
nearest_flat_index = valid_flat_indices[nearest_index]

# Map SSC bathymetry onto LO grid
depth_SSC_on_LO = (
    depth_SSC.ravel()[nearest_flat_index]
    .reshape(depth_LO.shape)
)

# ============================================================
# MAP SSM BATHYMETRY ONTO LIVE OCEAN GRID
# ============================================================

ssm_points = np.column_stack((
    lon_SSM,
    lat_SSM
))

valid_ssm = (
    np.isfinite(lon_SSM) &
    np.isfinite(lat_SSM) &
    np.isfinite(depth_SSM)
)

tree_SSM = cKDTree(ssm_points[valid_ssm])

lo_points = np.column_stack((
    lon_LO.ravel(),
    lat_LO.ravel()
))

# Find nearest SSM cell for every LO cell
distance_to_SSM, nearest_index_ssm = tree_SSM.query(lo_points)

valid_flat_indices_ssm = np.flatnonzero(valid_ssm)
nearest_flat_index_ssm = valid_flat_indices_ssm[nearest_index_ssm]

# Map SSM bathymetry onto LO grid
depth_SSM_on_LO = (
    depth_SSM[nearest_flat_index_ssm]
    .reshape(depth_LO.shape)
)

# ============================================================
# IDENTIFY LO CELLS WITHOUT SSC BATHYMETRY
# ============================================================

# LO wet cells where mapped SSC bathymetry is missing
missing_SSC = (
    np.isfinite(depth_LO) &
    ~np.isfinite(depth_SSC_on_LO) &
    (mask_ps == 1)
)

print(
    'LO wet cells missing from SSC:',
    np.sum(missing_SSC)
)

# Assign zero SSC bathymetry to these cells
depth_SSC_on_LO[missing_SSC] = 0

# ============================================================
# IDENTIFY LO CELLS WITHOUT SSM BATHYMETRY
# ============================================================

inside_SSM = np.array([
    SSM_footprint_prepared.covers(
        Point(lon, lat)
    )
    for lon, lat in lo_points
])

inside_SSM = inside_SSM.reshape(depth_LO.shape)


# Find LO cells inside SSM mesh
inside_indices = np.flatnonzero(inside_SSM.ravel())

# LO wet cells absent from SSM
missing_SSM = (
    (mask_ps == 1) &
    np.isfinite(depth_LO) &
    ~inside_SSM
)

# Set SSM bathymetry to zero in cells outside its mesh
depth_SSM_on_LO[missing_SSM] = 0

# ============================================================
# BATHYMETRY DIFFERENCE
# ============================================================

depth_difference = depth_LO - depth_SSC_on_LO

depth_difference_plot = np.where(
    mask_ps == 1,
    depth_difference,
    np.nan
)

depth_difference_LO_SSM = depth_LO - depth_SSM_on_LO

depth_difference_LO_SSM_plot = np.where(
    mask_ps == 1,
    depth_difference_LO_SSM,
    np.nan
)

# ============================================================
# COLORMAPS
# ============================================================

# Diverging colormaps
cmap_SSC_LO = LinearSegmentedColormap.from_list(
    'SSC_LO',
    ["#004A75", 'white', "#982900"]
)

cmap_SSM_LO = LinearSegmentedColormap.from_list(
    'SSM_LO',
    ["#00664B", 'white', "#982900"]
)
# ============================================================
# PLOT BATHYMETRY DIFFERENCE
# ============================================================

# LO - SSC
fig, ax = plt.subplots(
    figsize=(8, 7),
    constrained_layout=True
)

# Use a symmetric color scale around zero
diff_max = np.nanmax(np.abs(depth_difference_plot))

pcm = ax.pcolormesh(
    lon_LO,
    lat_LO,
    depth_difference_plot,
    shading='auto',
    #cmap='RdBu_r',
    cmap=cmap_SSC_LO,
    vmin=-diff_max,
    vmax=diff_max
)

# Overlay cross-hatching where LO cells are absent from SSC
ax.contourf(
    lon_LO,
    lat_LO,
    missing_SSC.astype(int),
    levels=[0.5, 1.5],
    colors='none',
    hatches=['////']
)

ax.set_title('LiveOcean − SalishSeaCast Bathymetry')
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')

# ------------------------------------------------------------
# Colorbar
# ------------------------------------------------------------

cbar = fig.colorbar(
    pcm,
    ax=ax,
    shrink=0.85,
    pad=0.02
)

cbar.set_label('LO - SSC bottom depth (m)')

# ------------------------------------------------------------
# MAP EXTENT — PUGET SOUND ONLY
# ------------------------------------------------------------

ps_lon = mask_lon[mask_ps == 1]
ps_lat = mask_lat[mask_ps == 1]

lon_min = np.nanmin(ps_lon)
lon_max = np.nanmax(ps_lon)
lat_min = np.nanmin(ps_lat)
lat_max = np.nanmax(ps_lat)

lon_pad = 0.02
lat_pad = 0.02

ax.set_xlim(
    lon_min - lon_pad,
    lon_max + lon_pad
)

ax.set_ylim(
    lat_min - lat_pad,
    lat_max + lat_pad
)

plt.savefig(
    'bathymetry_difference_LO_minus_SSC.png',
    dpi=300,
    bbox_inches='tight'
)

print('Figure saved to:', Path('bathymetry_difference_LO_minus_SSC.png').resolve())

# LO - SSM
fig, ax = plt.subplots(
    figsize=(8, 7),
    constrained_layout=True
)

pcm = ax.pcolormesh(
    lon_LO,
    lat_LO,
    depth_difference_LO_SSM_plot,
    cmap=cmap_SSM_LO,
    shading='auto',
    vmin=-diff_max,
    vmax=diff_max
)

cbar = fig.colorbar(
    pcm,
    ax=ax,
    shrink=0.85,
    pad=0.02
)
cbar.set_label('LO - SSM bottom depth (m)')

# Overlay cross-hatching where LO cells are absent from SSM
ax.contourf(
    lon_LO,
    lat_LO,
    missing_SSM.astype(int),
    levels=[0.5, 1.5],
    colors='none',
    hatches=['////']
)

ax.set_title('LiveOcean − Salish Sea Model Bathymetry')
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')

ax.set_xlim(
    lon_min - lon_pad,
    lon_max + lon_pad
)

ax.set_ylim(
    lat_min - lat_pad,
    lat_max + lat_pad
)

plt.savefig(
    'bathymetry_difference_LO_minus_SSM.png',
    dpi=300,
    bbox_inches='tight'
)
plt.show()
print('Figure saved to:', Path('bathymetry_difference_LO_minus_SSM.png').resolve())

# ============================================================
# BOTTOM 14.6% THICKNESS
# ============================================================

thick_LO = ds_LO['thick_bot146'].values
thick_SSC = ds_SSC['thick_bot146'].values
thick_SSM = ds_SSM['thick_bot'].values

# ============================================================
# MAP SSC THICKNESS ONTO LIVE OCEAN GRID
# ============================================================

thick_SSC_on_LO = np.empty_like(thick_LO)

for t in range(thick_SSC.shape[0]):

    thick_SSC_on_LO[t, :, :] = (
        thick_SSC[t, :, :].ravel()[nearest_flat_index]
        .reshape(thick_LO.shape[1:])
    )

# Use missing-cell mask from bathymetry comparison
thick_SSC_on_LO[:, missing_SSC] = 0

# ============================================================
# MAP SSM THICKNESS ONTO LIVE OCEAN GRID
# ============================================================

# Find nearest SSM node ONLY for LO cells inside SSM footprint
_, nearest_index_ssm = tree_SSM.query(
    lo_points[inside_indices]
)

nearest_flat_index_ssm = (
    valid_flat_indices_ssm[nearest_index_ssm]
)

thick_SSM_on_LO = np.full(
    (thick_SSM.shape[0], *depth_LO.shape),
    np.nan
)

for t in range(thick_SSM.shape[0]):

    thick_SSM_on_LO[t].ravel()[inside_indices] = (
        thick_SSM[t, nearest_flat_index_ssm]
    )
    
# ------------------------------------------------------------
# Assign zero thickness where SSM has no grid coverage
# ------------------------------------------------------------

thick_SSM_on_LO[:, missing_SSM] = 0

# ============================================================
# THICKNESS DIFFERENCE
# ============================================================

thick_difference = thick_LO - thick_SSC_on_LO

mean_thick_difference = np.nanmean(
    thick_difference,
    axis=0
)

# Apply Puget Sound mask
mean_thick_difference_plot = np.where(
    mask_ps == 1,
    mean_thick_difference,
    np.nan
)

thick_difference_LO_SSM = thick_LO - thick_SSM_on_LO

mean_thick_difference_LO_SSM = np.nanmean(
    thick_difference_LO_SSM,
    axis=0
)

mean_thick_difference_LO_SSM_plot = np.where(
    mask_ps == 1,
    mean_thick_difference_LO_SSM,
    np.nan
)

# ============================================================
# PLOT THICK_BOT146 DIFFERENCE LO SSC
# ============================================================

fig, ax = plt.subplots(
    figsize=(8, 7),
    constrained_layout=True
)

# Symmetric color scale centered at zero
diff_max = np.nanmax(np.abs(mean_thick_difference_plot))

pcm = ax.pcolormesh(
    lon_LO,
    lat_LO,
    mean_thick_difference_plot,
    shading='auto',
    #cmap='RdBu_r',
    cmap= cmap_SSC_LO,
    vmin=-diff_max,
    vmax=diff_max
)

# Overlay cross-hatching where LO cells are absent from SSM
ax.contourf(
    lon_LO,
    lat_LO,
    missing_SSC.astype(int),
    levels=[0.5, 1.5],
    colors='none',
    hatches=['////']
)

ax.set_title(
    'LiveOcean − SalishSeaCast\n'
    'Mean Bottom 14.6% Layer Thickness Difference'
)

ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')

# Colorbar
cbar = fig.colorbar(
    pcm,
    ax=ax,
    shrink=0.85,
    pad=0.02
)

cbar.set_label(
    'LO - SSC bottom layer difference (m)'
)

# ============================================================
# MAP EXTENT — PUGET SOUND ONLY
# ============================================================

ps_lon = mask_lon[mask_ps == 1]
ps_lat = mask_lat[mask_ps == 1]

lon_min = np.nanmin(ps_lon)
lon_max = np.nanmax(ps_lon)
lat_min = np.nanmin(ps_lat)
lat_max = np.nanmax(ps_lat)

lon_pad = 0.02
lat_pad = 0.02

ax.set_xlim(
    lon_min - lon_pad,
    lon_max + lon_pad
)

ax.set_ylim(
    lat_min - lat_pad,
    lat_max + lat_pad
)

plt.savefig(
    'thick_bot146_difference_LO_minus_SSC.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print('Figure saved to:', Path('thick_bot146_difference_LO_minus_SSC.png').resolve())

# ============================================================
# PLOT THICK_BOT146 DIFFERENCE LO SSM
# ============================================================

fig, ax = plt.subplots(
    figsize=(8, 7),
    constrained_layout=True
)

pcm = ax.pcolormesh(
    lon_LO,
    lat_LO,
    mean_thick_difference_LO_SSM_plot,
    shading='auto',
    cmap= cmap_SSM_LO,
    vmin=-diff_max,
    vmax=diff_max
)

# Overlay cross-hatching where LO cells are absent from SSM
ax.contourf(
    lon_LO,
    lat_LO,
    missing_SSM.astype(int),
    levels=[0.5, 1.5],
    colors='none',
    hatches=['////']
)

ax.set_title(
    'LiveOcean − Salish Sea Model\n'
    'Mean Bottom 14.6% Layer (Bottom SSM layer) Thickness Difference'
)

ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')

# Colorbar
cbar = fig.colorbar(
    pcm,
    ax=ax,
    shrink=0.85,
    pad=0.02
)

cbar.set_label(
    'LO - SSM bottom layer difference (m)'
)

ax.set_xlim(
    lon_min - lon_pad,
    lon_max + lon_pad
)

ax.set_ylim(
    lat_min - lat_pad,
    lat_max + lat_pad
)

plt.savefig(
    'thick_bot146_difference_LO_minus_SSM.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print('Figure saved to:', Path('thick_bot146_difference_LO_minus_SSM.png').resolve())

# ============================================================
# TRANSFORM MODEL COORDINATES TO NOAA PROJECTION
# ============================================================

transformer = Transformer.from_crs(
    'EPSG:4326',
    'EPSG:26910',
    always_xy=True
)

# LiveOcean coordinates
X_LO, Y_LO = transformer.transform(lon_LO, lat_LO)

# SSC coordinates
X_SSC, Y_SSC = transformer.transform(lon_SSC, lat_SSC)

# SSM coordinates
X_SSM, Y_SSM = transformer.transform(lon_SSM, lat_SSM)

x_NOAA = ds_NOAA['x'].values
y_NOAA = ds_NOAA['y'].values

# ============================================================
# PLOT NOAA BATHYMETRY AND MODEL CONTOURS
# ============================================================

fig, ax = plt.subplots(figsize=(11, 10))

# NOAA bathymetry background
pcm = ax.pcolormesh(
    x_NOAA,
    y_NOAA,
    depth_NOAA,
    shading='auto',
    cmap=cmocean.cm.deep,
    vmin=-5,
    vmax=250,
    rasterized=True
)

# LiveOcean contours
cs_LO = ax.contour(
    X_LO,
    Y_LO,
    depth_LO_plot,
    levels=[20, 50, 100, 150, 200],
    colors='#D55E00',
    linewidths=1.2
)

# SSC contours
cs_SSC = ax.contour(
    X_SSC,
    Y_SSC,
    depth_SSC_plot,
    levels=[20, 50, 100, 150, 200],
    colors='#0072B2',
    linewidths=1.2,
    linestyles='dashed'
)

# SSM contours
cs_SSM = ax.tricontour(
    X_SSM,
    Y_SSM,
    depth_SSM,
    levels=[20, 50, 100, 150, 200],
    colors='#009E73',
    linewidths=1.2
)

# ------------------------------------------------------------
# Colorbar and Labels
# ------------------------------------------------------------

cbar = fig.colorbar(
    pcm,
    ax=ax,
    shrink=0.8,
    pad=0.02
)

cbar.set_label(
    'NOAA Bathymetric Depth (m; positive downward)'
)

ax.set_xlabel('Easting (m)')
ax.set_ylabel('Northing (m)')

ax.set_title(
    'Puget Sound Bathymetry: NOAA DEM and Model Contours'
)

ax.set_aspect('equal', adjustable='box')

ax.legend(
    handles=[
        plt.Line2D([0], [0], color='#D55E00', label='LiveOcean'),
        plt.Line2D([0], [0], color='#0072B2',
                   linestyle='--', label='SalishSeaCast'),
        plt.Line2D([0], [0], color='#009E73', label='SalishSeaModel')
    ],
    loc='lower right'
)

plt.tight_layout()

plt.savefig(
    'bathymetry_NOAA_contours_comparison.png',
    dpi=300,
    bbox_inches='tight'
)

print('Figure saved to:', Path('bathymetry_NOAA_contours_comparison.png').resolve())

# ============================================================
# EAST-WEST BATHYMETRY CROSS SECTION: MAIN BASIN
# ============================================================

# ------------------------------------------------------------
# DEFINE TRANSECT
# ------------------------------------------------------------

# Approximate east-west transect through Main Basin.
# Adjust latitude to move the transect north or south.
transect_lat = 47.76

# Restrict transect to Main Basin longitude range
lon_min = -122.55
lon_max = -122.35

transect_lon = np.linspace(lon_min, lon_max, 500)
transect_lat_array = np.full_like(transect_lon, transect_lat)

transect_points = np.column_stack((
    transect_lon,
    transect_lat_array
))
# ------------------------------------------------------------
# EXTRACT LIVE OCEAN BATHYMETRY
# ------------------------------------------------------------

lo_wet = (
    (mask_rho == 1) &
    np.isfinite(depth_LO)
)

lo_points = np.column_stack((
    lon_LO[lo_wet],
    lat_LO[lo_wet]
))

tree_LO = cKDTree(lo_points)

_, idx_LO = tree_LO.query(
    np.column_stack((
        transect_lon,
        np.full_like(transect_lon, transect_lat)
    ))
)

depth_LO_section = depth_LO[lo_wet][idx_LO]

# ------------------------------------------------------------
# EXTRACT SSC BATHYMETRY
# ------------------------------------------------------------

ssc_wet = np.isfinite(depth_SSC)

ssc_points = np.column_stack((
    lon_SSC[ssc_wet],
    lat_SSC[ssc_wet]
))

tree_SSC = cKDTree(ssc_points)

_, idx_SSC = tree_SSC.query(
    np.column_stack((
        transect_lon,
        np.full_like(transect_lon, transect_lat)
    ))
)

depth_SSC_section = depth_SSC[ssc_wet][idx_SSC]

# ------------------------------------------------------------
# EXTRACT SSM BATHYMETRY
# ------------------------------------------------------------

ssm_wet = (
    np.isfinite(lon_SSM) &
    np.isfinite(lat_SSM) &
    np.isfinite(depth_SSM)
)

ssm_points = np.column_stack((
    lon_SSM[ssm_wet],
    lat_SSM[ssm_wet]
))

tree_SSM = cKDTree(ssm_points)

_, idx_SSM = tree_SSM.query(
    np.column_stack((
        transect_lon,
        np.full_like(transect_lon, transect_lat)
    ))
)

depth_SSM_section = depth_SSM[ssm_wet][idx_SSM]

# ------------------------------------------------------------
# EXTRACT NOAA BATHYMETRY
# ------------------------------------------------------------

# NOAA DEM coordinates are NAD83 / UTM Zone 10N (EPSG:26910)

# Transform transect coordinates into NOAA projection
transformer = Transformer.from_crs(
    'EPSG:4326',
    'EPSG:26910',
    always_xy=True
)

transect_x, transect_y = transformer.transform(
    transect_lon,
    transect_lat_array
)

transect_points_UTM = np.column_stack((
    transect_x,
    transect_y
))

# NOAA raster coordinates
x_NOAA = ds_NOAA['x'].values
y_NOAA = ds_NOAA['y'].values

X_NOAA, Y_NOAA = np.meshgrid(
    x_NOAA,
    y_NOAA
)

# Extract elevation and mask fill values
elev_NOAA = ds_NOAA['Band1'].values.copy()

fill_value = ds_NOAA['Band1'].encoding['_FillValue']
elev_NOAA[elev_NOAA == fill_value] = np.nan

# Convert elevation to positive-down depth
depth_NOAA = -elev_NOAA

# Build NOAA nearest-neighbor tree using valid raster pixels
noaa_valid = np.isfinite(depth_NOAA)

noaa_points = np.column_stack((
    X_NOAA[noaa_valid],
    Y_NOAA[noaa_valid]
))

tree_NOAA = cKDTree(noaa_points)

# Query nearest NOAA pixel for each transect location
distance_NOAA, idx_NOAA = tree_NOAA.query(
    transect_points_UTM
)

depth_NOAA_section = depth_NOAA[noaa_valid][idx_NOAA]

# ------------------------------------------------------------
# PLOT
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 4))

ax.plot(
    transect_lon,
    depth_NOAA_section,
    color='black',
    linewidth=1,
    label='NOAA DEM',
    zorder=4
)

ax.plot(
    transect_lon,
    depth_LO_section,
    color='#D55E00',
    linewidth=2,
    label='LiveOcean'
)

ax.plot(
    transect_lon,
    depth_SSC_section,
    color='#0072B2',
    linewidth=2,
    label='SalishSeaCast'
)

ax.plot(
    transect_lon,
    depth_SSM_section,
    color='#009E73',
    linewidth=2,
    label='SSM PNNL'
)

# Positive-down depth axis
ax.set_ylim(275, 0)

ax.set_xlabel('Longitude')
ax.set_ylabel('Bathymetric depth (m)')
ax.set_title(
    f'Main Basin East–West Bathymetry Cross Section '
    f'({transect_lat:.2f}°N)'
)

ax.grid(alpha=0.3)
ax.legend()

plt.tight_layout()
plt.show()

plt.savefig(
    'bathymetry_crosssection_comparison.png',
    dpi=300,
    bbox_inches='tight'
)

print('Figure saved to:', Path('bathymetry_crosssection_comparison.png').resolve())

# ============================================================
# MAP EAST-WEST TRANSECT LOCATION
# ============================================================

fig, ax = plt.subplots(figsize=(6, 4))

pfun.add_coast(ax, color='black', linewidth=0.8)

# Transect line
ax.plot(
    [lon_min, lon_max],
    [transect_lat, transect_lat],
    color='red',
    linewidth=2.5,
)

ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
ax.set_title('Cross-Section Location')

ax.set_xlim(lon_min - 0.1, lon_max + 0.1)
ax.set_ylim(47.4, 48.3)
ax.set_aspect('equal', adjustable='box')

plt.tight_layout()
plt.show()
plt.savefig(
    'bathymetry_crosssection_map.png',
    dpi=300,
    bbox_inches='tight'
)

print('Figure saved to:', Path('bathymetry_crosssection_map.png').resolve())

# ============================================================
# HISTOGRAM: BATHYMETRY DISTRIBUTION
# ALL PUGET SOUND GRID CELLS
# ============================================================

# ------------------------------------------------------------
# Extract valid bathymetry values for each model
# ------------------------------------------------------------

# LiveOcean: wet Puget Sound rho cells
depth_hist_LO = depth_LO_plot[
    (mask_ps == 1) &
    (mask_rho == 1) &
    np.isfinite(depth_LO_plot)
]

# SalishSeaCast: finite Puget Sound cells
depth_hist_SSC = depth_SSC_plot[
    np.isfinite(depth_SSC_plot)
]

# SSM: Puget Sound triangular elements
depth_hist_SSM = depth_SSM_plot[
    np.isfinite(depth_SSM_plot)
]

# ------------------------------------------------------------
# Print statistics
# ------------------------------------------------------------

print('\nBATHYMETRY DISTRIBUTION STATISTICS')

for name, values in [
    ('LiveOcean', depth_hist_LO),
    ('SalishSeaCast', depth_hist_SSC),
    ('SSM', depth_hist_SSM)
]:

    print(f'\n{name}')
    print('Number of cells/elements:', len(values))
    print('Mean depth:', np.mean(values))
    print('Median depth:', np.median(values))
    print('Minimum depth:', np.min(values))
    print('Maximum depth:', np.max(values))

# ------------------------------------------------------------
# COMMON HISTOGRAM BINS
# ------------------------------------------------------------

bin_width = 5  # meters

depth_max_hist = np.ceil(
    max(
        np.max(depth_hist_LO),
        np.max(depth_hist_SSC),
        np.max(depth_hist_SSM)
    ) / bin_width
) * bin_width

depth_bins = np.arange(
    0,
    depth_max_hist + bin_width,
    bin_width
)

# ------------------------------------------------------------
# PLOT OVERLAID HISTOGRAMS
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 6))

ax.hist(
    depth_hist_LO,
    bins=depth_bins,
    orientation='horizontal',
    color='#D55E00',
    alpha=0.45,
    edgecolor='#D55E00',
    linewidth=0.8,
    label=f'LiveOcean (n={len(depth_hist_LO):,})',
    density = True
)

ax.hist(
    depth_hist_SSC,
    bins=depth_bins,
    orientation='horizontal',
    color='#0072B2',
    alpha=0.45,
    edgecolor='#0072B2',
    linewidth=0.8,
    label=f'SalishSeaCast (n={len(depth_hist_SSC):,})',
    density = True
)

ax.hist(
    depth_hist_SSM,
    bins=depth_bins,
    orientation='horizontal',
    color='#009E73',
    alpha=0.45,
    edgecolor='#009E73',
    linewidth=0.8,
    label=f'SSM (n={len(depth_hist_SSM):,})',
    density= True
)

ax.set_ylabel('Model Bathymetric Depth (m)')
ax.set_xlabel('Probability Density')

ax.set_title(
    'Puget Sound Bathymetry Distribution'
)

# Shallow at top, deep at bottom
ax.invert_yaxis()
ax.set_ylim(depth_max_hist, 0)

ax.legend()

ax.grid(
    axis='y',
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    'bathymetry_depth_distribution_histogram.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print(
    'Figure saved to:',
    Path('bathymetry_depth_distribution_histogram.png').resolve()
)