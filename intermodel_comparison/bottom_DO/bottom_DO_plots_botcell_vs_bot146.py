"""
This script calculates hypoxic area and volume for LiveOcean and SSC output, comparing hypoxia
calculated from the bottom 14.6% of the water column to the bottom cell values.
reading netCDF files from LO_output/intermodel_comparison/bottom_DO

This script searches for yearly box extractions in LO_output, for the
region "pugetsoundDO". It uses the file created by get_bottom_DO_nc.py.
"""

# import things
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.tri as mtri
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import FuncNorm, ListedColormap
from scipy.spatial import cKDTree
from pyproj import Transformer
from lo_tools import Lfun
from lo_tools import plotting_functions as pfun
import cmocean
import cmocean.tools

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

out_dir = Ldir['LOo'] / 'intermodel_comparison' / 'bottom_DO_plots'
out_dir.mkdir(parents=True, exist_ok=True)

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

# ============================================================
# SSC GRID
# ============================================================

lon_SSC = ds_SSC['nav_lon'].values
lat_SSC = ds_SSC['nav_lat'].values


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
# SSC CELL AREA
#
# so estimate horizontal area from lon/lat.
# ============================================================

R = 6371000.0

lat_rad = np.deg2rad(lat_SSC)
lon_rad = np.deg2rad(lon_SSC)

dlat = np.gradient(lat_rad, axis=0)
dlon = np.gradient(lon_rad, axis=1)

DY_SSC = R * np.abs(dlat)
DX_SSC = (
    R *
    np.abs(dlon) *
    np.cos(lat_rad)
)

DA_SSC = DX_SSC * DY_SSC * 1e-6  # m2 to km2

DA_SSC = DA_SSC * mask_ps_SSC 

# ============================================================
# LIVE OCEAN
# Bottom 14.6% of water column and bottom cell
# ============================================================

DO_LO = ds_LO['DO_bot146'].values
hyp_thick_LO = ds_LO['hyp_thick'].values

# Hypoxic cells
hypoxic_LO = DO_LO <= 2.0

DO_LO_bot = ds_LO['DO_bot'].values
hyp_thick_LO_bot = ds_LO['thick_bot'].values

# Hypoxic cells
hypoxic_LO_bot = DO_LO_bot <= 2.0

# ------------------------------------------------------------
# Hypoxic area
# ------------------------------------------------------------

# DA_ps is already masked to Puget Sound, so multiplying by DA applies mask
hyp_area_LO_ts = np.sum(
    hypoxic_LO * DA_ps[None, :, :],
    axis=(1, 2)
)

hyp_area_LO_bot_ts = np.sum(
    hypoxic_LO_bot * DA_ps[None, :, :],
    axis=(1, 2)
)

# ------------------------------------------------------------
# Hypoxic volume
# ------------------------------------------------------------

# hyp_thick = m
# DA_ps = km2
hyp_volume_LO_ts = np.nansum(
    hypoxic_LO *
    hyp_thick_LO *
    DA_ps[None, :, :],
    axis=(1, 2) 
)/1e3

# ============================================================
# SALISHSEACAST
# Bottom 14.6% of water column and bottom cell
# ============================================================

DO_SSC = ds_SSC['DO_bot146'].values
hyp_thick_SSC = ds_SSC['hyp_thick'].values

# Hypoxic cells
hypoxic_SSC = DO_SSC <= 2.0

DO_SSC_bot = ds_SSC['DO_bot'].values
hyp_thick_SSC_bot = ds_SSC['thick_bot'].values

# Hypoxic cells
hypoxic_SSC_bot = DO_SSC_bot <= 2.0

# ------------------------------------------------------------
# Hypoxic area
# ------------------------------------------------------------

# DA_SSC is already masked to Puget Sound
hyp_area_SSC_ts = np.sum(
    hypoxic_SSC *
    DA_SSC[None, :, :],
    axis=(1, 2)
)

hyp_area_SSC_bot_ts = np.sum(
    hypoxic_SSC_bot *
    DA_SSC[None, :, :],
    axis=(1, 2)
)

# ------------------------------------------------------------
# Hypoxic volume
# ------------------------------------------------------------

# hyp_thick = m
# DA_SSC = km2
hyp_volume_SSC_ts = np.nansum(
    hypoxic_SSC *
    hyp_thick_SSC *
    DA_SSC[None, :, :],
    axis=(1, 2)
)/ 1e3 # convert m hyp thick to km --> km3

# ============================================================
# TOTAL WATER VOLUME
# ============================================================

# ------------------------------------------------------------
# LIVE OCEAN
# ------------------------------------------------------------

depth_bot_LO = ds_LO['depth_bot'].values

total_volume_LO = np.nansum(
    depth_bot_LO * DA_ps
) / 1e3   # m * km2 -> km3


# ------------------------------------------------------------
# SALISHSEACAST
# ------------------------------------------------------------

depth_bot_SSC = ds_SSC['depth_bot'].values

total_volume_SSC = np.nansum(
    depth_bot_SSC * DA_SSC
) / 1e3   # m * km2 -> km3


print(f'LiveOcean total volume: {total_volume_LO:.2f} km3')
print(f'SalishSeaCast total volume: {total_volume_SSC:.2f} km3')

# ============================================================
# PLOT HYPOXIC AREA AND VOLUME TS
# ============================================================

# ------------------------------------------------------------
# Hypoxic area
# ------------------------------------------------------------

print('Plotting hypoxic area time series')

fig, ax = plt.subplots(figsize=(11, 4.5))

ax.plot(
    pd.to_datetime(ds_LO['ocean_time'].values),
    hyp_area_LO_ts, linewidth=2, color= 'red', label='LiveOcean'
)

ax.plot(
    pd.to_datetime(ds_LO['ocean_time'].values),
    hyp_area_SSC_ts, linewidth=2, color= 'blue', label='SalishSeaCast'
)

ax.set_ylabel(
    'Hypoxic Area (km$^2$)', fontsize=12)
ax.set_xlabel('Date', fontsize=12)
ax.grid(visible=True, axis='both', color='silver', linestyle='--')
ax.legend(loc='upper right')

ax.xaxis.set_major_formatter(
    mdates.DateFormatter('%Y-%m')
)

ax.tick_params(
    axis='x', rotation=30)
ax.tick_params(
    axis='both', labelsize=11)

ax.set_title('Hypoxic Area — Bottom 14.6%', fontsize=13)

plt.savefig(
    out_dir / 'hypoxic_area_comparison.png',
    dpi=300,
    bbox_inches='tight'
)
plt.show()

# ------------------------------------------------------------
# Hypoxic volume
# ------------------------------------------------------------

print('Plotting hypoxic volume time series')

fig, ax = plt.subplots(figsize=(11, 4.5))

ax.plot(
    pd.to_datetime(ds_LO['ocean_time'].values),
    hyp_volume_LO_ts, linewidth=2, color= 'red', label='LiveOcean'
)

ax.plot(
    pd.to_datetime(ds_LO['ocean_time'].values),
    hyp_volume_SSC_ts, linewidth=2, color= 'blue', label='SalishSeaCast'
)

ax.set_ylabel(
    'Hypoxic Volume (km$^3$)', fontsize=12)
ax.set_xlabel('Date', fontsize=12)
ax.grid(visible=True, axis='both', color='silver', linestyle='--')
ax.legend(loc='upper right')

ax.xaxis.set_major_formatter(
    mdates.DateFormatter('%Y-%m')
)

ax.tick_params(
    axis='x', rotation=30)
ax.tick_params(
    axis='both', labelsize=11)

ax.set_title('Hypoxic Volume', fontsize=13)

plt.savefig(
    out_dir / 'hypoxic_volume_comparison.png',
    dpi=300,
    bbox_inches='tight'
)
plt.show()

# ============================================================
# PLOT HYPOXIC VOLUME (% OF TOTAL VOLUME)
# ============================================================

hyp_volume_pct_LO = (
    hyp_volume_LO_ts / total_volume_LO
) * 100

hyp_volume_pct_SSC = (
    hyp_volume_SSC_ts / total_volume_SSC
) * 100

print('Plotting hypoxic volume as percent of total volume')

fig, ax = plt.subplots(figsize=(11, 4.5))

ax.plot(
    pd.to_datetime(ds_LO['ocean_time'].values),
    hyp_volume_pct_LO,
    linewidth=2,
    color='red',
    label='LiveOcean'
)

ax.plot(
    pd.to_datetime(ds_LO['ocean_time'].values),
    hyp_volume_pct_SSC,
    linewidth=2,
    color='blue',
    label='SalishSeaCast'
)

ax.set_ylabel(
    'Hypoxic Volume (% of Total Volume)',
    fontsize=12
)

ax.set_xlabel('Date', fontsize=12)

ax.grid(
    visible=True,
    axis='both',
    color='silver',
    linestyle='--'
)

ax.legend(loc='upper right')

ax.xaxis.set_major_formatter(
    mdates.DateFormatter('%Y-%m')
)

ax.tick_params(
    axis='x',
    rotation=30
)

ax.tick_params(
    axis='both',
    labelsize=11
)

ax.set_title(
    'Hypoxic Volume (% of Total Volume)',
    fontsize=13
)

plt.savefig(
    out_dir / 'hypoxic_volume_percent_comparison.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()

# ============================================================
# HYPOXIA OCCURRENCE
# ============================================================

# ------------------------------------------------------------
# LiveOcean
# ------------------------------------------------------------

# Coordinates must match the bottom_DO / Puget Sound box grid
lon_LO = box_ds['lon_rho'].values
lat_LO = box_ds['lat_rho'].values

DO_LO = ds_LO['DO_bot146'].values
# DO_LO = ds_LO['DO_bot'].values

# Hypoxic = DO <= 2 mg/L
hypoxic_LO = DO_LO <= 2.0
# hypoxic_LO = DO_LO <= 3.0

# Count hypoxic occurrences
hyp_count_LO = np.sum(hypoxic_LO, axis=0)

hyp_count_LO_plot = np.where(
    mask_ps == 1,
    hyp_count_LO,
    np.nan
)

# Count valid model output times
valid_count_LO = np.sum(np.isfinite(DO_LO), axis=0)

# Occurrence as percentage of valid time steps
hyp_occurrence_LO = np.full_like(
    valid_count_LO,
    np.nan,
    dtype=float
)

np.divide(
    100 * hyp_count_LO,
    valid_count_LO,
    out=hyp_occurrence_LO,
    where=valid_count_LO > 0
)

# ------------------------------------------------------------
# SSC
# ------------------------------------------------------------

DO_SSC = ds_SSC['DO_bot146'].values
# DO_SSC = ds_SSC['DO_bot'].values

hypoxic_SSC = DO_SSC <= 2.0
# hypoxic_SSC = DO_SSC <= 3.0

hyp_count_SSC = np.sum(hypoxic_SSC, axis=0)

hyp_count_SSC_plot = np.where(
    mask_ps_SSC,
    hyp_count_SSC,
    np.nan
)

valid_count_SSC = np.sum(np.isfinite(DO_SSC), axis=0)

hyp_occurrence_SSC = np.full_like(
    valid_count_SSC,
    np.nan,
    dtype=float
)

np.divide(
    100 * hyp_count_SSC,
    valid_count_SSC,
    out=hyp_occurrence_SSC,
    where=valid_count_SSC > 0
)

# ============================================================
# PLOT HYPOXIA OCCURRENCE
# ============================================================

print('Plotting hypoxic ocurrence in bottom 14.6% of water column')

occurrence_max = np.nanmax([
    np.nanmax(hyp_occurrence_LO),
    np.nanmax(hyp_occurrence_SSC),
])

hyp_occurrence_LO_plot = np.where(
    mask_ps == 1,
    hyp_occurrence_LO,
    np.nan
)

hyp_occurrence_SSC_plot = np.where(
    mask_ps_SSC,
    hyp_occurrence_SSC,
    np.nan
)

# ------------------------------------------------------------
# Common map extent
# ------------------------------------------------------------

ps_lon = mask_lon[mask_ps == 1]
ps_lat = mask_lat[mask_ps == 1]

lon_min, lon_max = np.nanmin(ps_lon), np.nanmax(ps_lon)
lat_min, lat_max = np.nanmin(ps_lat), np.nanmax(ps_lat)

lon_pad = 0.02
lat_pad = 0.02

# ------------------------------------------------------------
# Color map
# ------------------------------------------------------------

# Color map
# cmap = "jet"
cmap= plt.cm.jet.copy()
cmap.set_under('white'),

# ------------------------------------------------------------
# Plot
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 6),
    constrained_layout=True
)

# ------------------------------------------------------------
# LO
# ------------------------------------------------------------

pcm1 = axes[0].pcolormesh(
    lon_LO,
    lat_LO,
    # hyp_occurrence_LO_plot, # as percentage
    hyp_count_LO_plot,
    shading='auto',
    cmap = cmap,
    vmin=0.001,
    # vmax=occurrence_max
    vmax= 140
)

axes[0].set_title('LO: Bottom Hypoxia (DO ≤ 2.0 mg/L) Occurrence [Days]')
axes[0].set_xlabel('Longitude')
axes[0].set_ylabel('Latitude')
axes[0].set_xlim(lon_min - lon_pad, lon_max + lon_pad)
axes[0].set_ylim(lat_min - lat_pad, lat_max + lat_pad)

pfun.add_coast(axes[0], color='black', linewidth=0.8)

cbar = fig.colorbar(
    pcm1,
    ax=axes[0]
)

cbar.set_label(
    #'Hypoxic occurrence (%)'
    'Hypoxic days count'
)

# ------------------------------------------------------------
# SSC
# ------------------------------------------------------------

pcm2 = axes[1].pcolormesh(
    lon_SSC,
    lat_SSC,
    # hyp_occurrence_SSC_plot,
    hyp_count_SSC_plot,
    shading='auto',
    cmap= cmap,
    vmin=0.001,
    # vmax=occurrence_max
    vmax = 140
)

axes[1].set_title('SSC: Bottom Hypoxia (DO ≤ 2.0 mg/L) Occurrence [Days]')
axes[1].set_xlabel('Longitude')
axes[1].set_xlim(lon_min - lon_pad, lon_max + lon_pad)
axes[1].set_ylim(lat_min - lat_pad, lat_max + lat_pad)

pfun.add_coast(axes[1], color='black', linewidth=0.8)

cbar = fig.colorbar(
    pcm2,
    ax=axes[1]
)

cbar.set_label(
    #'Hypoxic occurrence (%)'
    'Hypoxic days count'
)


# ============================================================
# COMMON MAP EXTENT
# ============================================================

# for ax in axes.flat:
#     ax.set_xlim(
#         np.nanmin(mask_lon),
#         np.nanmax(mask_lon)
#     )
#     ax.set_ylim(
#         np.nanmin(mask_lat),
#         np.nanmax(mask_lat)
#     )
    
# ============================================================
# MAP EXTENT — PUGET SOUND ONLY
# ============================================================

ps_lon = mask_lon[mask_ps == 1]
ps_lat = mask_lat[mask_ps == 1]

lon_min = np.nanmin(ps_lon)
lon_max = np.nanmax(ps_lon)
lat_min = np.nanmin(ps_lat)
lat_max = np.nanmax(ps_lat)

# Add small padding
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


plt.savefig(
    out_dir / 'hypoxic_occurrence_comparison.png',
    dpi=300,
    bbox_inches='tight'
)
plt.show()

# ============================================================
# Average DO concentration in bottom 14.6% and bottom cell
# ============================================================

mean_DO_LO = np.nanmean(ds_LO['DO_bot146'].values, axis=0)
mean_DO_SSC = np.nanmean(ds_SSC['DO_bot146'].values, axis=0)

mean_DO_LO_bot = np.nanmean(ds_LO['DO_bot'].values, axis=0)
mean_DO_SSC_bot = np.nanmean(ds_SSC['DO_bot'].values, axis=0)

# Apply Puget Sound mask
mean_DO_LO_plot = np.where(mask_ps == 1, mean_DO_LO, np.nan)
mean_DO_SSC_plot = np.where(mask_ps_SSC, mean_DO_SSC, np.nan)

mean_DO_LO_bot_plot = np.where(mask_ps == 1, mean_DO_LO_bot, np.nan)
mean_DO_SSC_bot_plot = np.where(mask_ps_SSC, mean_DO_SSC_bot, np.nan)

# Common color scale for both models
DO_min = np.nanmin([
    np.nanmin(mean_DO_LO_plot),
    np.nanmin(mean_DO_SSC_plot),
])

DO_max = np.nanmax([
    np.nanmax(mean_DO_LO_plot),
    np.nanmax(mean_DO_SSC_plot),
])

print("Mean bottom 14.6% DO range:")
print("Minimum:", DO_min)
print("Maximum:", DO_max)

# ============================================================
# Plot spatially averaged bottom 14.6% DO
# ============================================================

print('Plotting average DO in bottom 14.6% of water column')

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 6),
    constrained_layout=True
)

# ------------------------------------------------------------
# LiveOcean
# ------------------------------------------------------------

pcm1 = axes[0].pcolormesh(
    lon_LO,
    lat_LO,
    mean_DO_LO_plot,
    shading='auto',
    cmap='viridis_r',
    vmin=DO_min,
    vmax=DO_max
)

axes[0].set_title('LiveOcean')
axes[0].set_xlabel('Longitude')
axes[0].set_ylabel('Latitude')

pfun.add_coast(axes[0], color='black', linewidth=0.8)

# ------------------------------------------------------------
# SalishSeaCast
# ------------------------------------------------------------

pcm2 = axes[1].pcolormesh(
    lon_SSC,
    lat_SSC,
    mean_DO_SSC_plot,
    shading='auto',
    cmap='viridis_r',
    vmin=DO_min,
    vmax=DO_max
)

axes[1].set_title('SalishSeaCast')
axes[1].set_xlabel('Longitude')
axes[1].set_ylabel('Latitude')

pfun.add_coast(axes[1], color='black', linewidth=0.8)

# ------------------------------------------------------------
# Same colorbar for all
# ------------------------------------------------------------

cbar = fig.colorbar(
    pcm2,
    ax=axes,
    shrink=0.85,
    pad=0.02
)

cbar.set_label('Mean DO in bottom 14.6% (mg/L)')

# limits from map extent above
for ax in axes:
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)

plt.savefig(
    out_dir / 'mean_DO_bottom146_comparison.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()


# ============================================================
# Daily DO concentration in bottom 14.6% animation
# with hypoxic area time series
# ============================================================

# Apply Puget Sound mask
DO_LO_plot = np.where(
    mask_ps[None, :, :] == 1,
    DO_LO,
    np.nan
)

DO_SSC_plot = np.where(
    mask_ps_SSC[None, :, :],
    DO_SSC,
    np.nan
)

DO_LO_bot_plot = np.where(
    mask_ps[None, :, :] == 1,
    DO_LO_bot,
    np.nan
)

DO_SSC_bot_plot = np.where(
    mask_ps_SSC[None, :, :],
    DO_SSC,
    np.nan
)

# mask nans for plotting
DO_LO_frame = np.ma.masked_invalid(DO_LO_plot[0, :, :])
DO_SSC_frame = np.ma.masked_invalid(DO_SSC_plot[0, :, :])

DO_LO_bot_frame = np.ma.masked_invalid(DO_LO_bot_plot[0, :, :])
DO_SSC_bot_frame = np.ma.masked_invalid(DO_SSC_bot_plot[0, :, :])

# ------------------------------------------------------------
# Common color scale for both models and all days
# ------------------------------------------------------------

# DO_min = np.nanmin([
#     np.nanmin(DO_LO_plot),
#     np.nanmin(DO_SSC_plot),
#     np.nanmin(DO_elem)
# ])

# DO_max = np.nanmax([
#     np.nanmax(DO_LO_plot),
#     np.nanmax(DO_SSC_plot),
#     np.nanmax(DO_elem)
# ])

# Original oxygen colormap
cmap = cmocean.cm.oxy

# Crop the upper 20% of the colormap (supersaturated colors)
cmap_oxy = cmocean.tools.crop_by_percent(
    cmap,
    20,
    which='max',
    N=None
).copy()

# Missing/invalid cells should not be colored as low oxygen
cmap_oxy.set_bad('white')

# Common oxygen limits for LO, SSC, and SSM
DO_min = 0.0
DO_max = 15.0  
DO_threshold = 2.0  # mg/L

# Map DO = 2 mg/L to 20% of the colormap
# Since we cropped the top 20% of the colormap, this becomes 25% of cropped colormap
hypoxic_fraction = 0.2 / 0.8 # 0.25

# explicitly preserve invalid values (NaN) 
def forward(x):
    x = np.asarray(x, dtype=float)
    out = np.full_like(x, np.nan)

    valid = np.isfinite(x)
    hypoxic = valid & (x <= DO_threshold)
    oxic = valid & (x > DO_threshold)

    out[hypoxic] = (
        hypoxic_fraction * x[hypoxic] / DO_threshold
    )

    out[oxic] = (
        hypoxic_fraction
        + (1 - hypoxic_fraction)
        * (x[oxic] - DO_threshold)
        / (DO_max - DO_threshold)
    )

    return out


def inverse(y):
    y = np.asarray(y, dtype=float)
    out = np.full_like(y, np.nan)

    valid = np.isfinite(y)
    hypoxic = valid & (y <= hypoxic_fraction)
    oxic = valid & (y > hypoxic_fraction)

    out[hypoxic] = (
        DO_threshold * y[hypoxic] / hypoxic_fraction
    )

    out[oxic] = (
        DO_threshold
        + (DO_max - DO_threshold)
        * (y[oxic] - hypoxic_fraction)
        / (1 - hypoxic_fraction)
    )

    return out

norm = FuncNorm(
    (forward, inverse),
    vmin=DO_min,
    vmax=DO_max,
    clip=True
)

# ------------------------------------------------------------
# Time
# ------------------------------------------------------------

time_LO = pd.to_datetime(ds_LO['ocean_time'].values)
time_SSC = pd.to_datetime(ds_LO['ocean_time'].values)

# ============================================================
# Create figure LIVEOCEAN
# ============================================================

fig = plt.figure(figsize=(18, 10))

gs = fig.add_gridspec(
    2, 3,
    width_ratios=[1, 1, 0.045],
    height_ratios=[1, 3],
    hspace=0.25,
    wspace=0.05
)

# Time series spans all three columns
ax_ts = fig.add_subplot(gs[0, :])

# Map panels
axes = [
    fig.add_subplot(gs[1, 0]),
    fig.add_subplot(gs[1, 1]),
]

# Dedicated colorbar axis
cax = fig.add_subplot(gs[1, 2])
# ------------------------------------------------------------
# Initial frame
# ------------------------------------------------------------

pcm1 = axes[0].pcolormesh(
    lon_LO,
    lat_LO,
    DO_LO_frame,
    shading='auto',
    # cmap='viridis_r',
    # vmin=DO_min,
    # vmax=DO_max,
    cmap=cmap_oxy,
    norm=norm,
)

pcm2 = axes[1].pcolormesh(
    lon_LO,
    lat_LO,
    DO_LO_bot_frame,
    shading='auto',
    # cmap='viridis_r',
    # vmin=DO_min,
    # vmax=DO_max,
    cmap=cmap_oxy,
    norm=norm,
)

pfun.add_coast(axes[0], color='black', linewidth=0.8)
pfun.add_coast(axes[1], color='black', linewidth=0.8)

# ------------------------------------------------------------
# Titles and labels
# ------------------------------------------------------------

axes[0].set_title('LiveOcean bottom 14.6%')
axes[1].set_title('LiveOcean bottom cell')
for ax in axes:
    ax.set_facecolor('white')
    
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')

    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)

# ------------------------------------------------------------
# Plot hypoxic area time series
# ------------------------------------------------------------

# Use the same dates as the animation frames
time = pd.to_datetime(time_LO)

ax_ts.plot(
    time, hyp_area_LO_bot_ts, label='LiveOcean bottom cell'
)

ax_ts.plot(
    time, hyp_area_LO_ts, linestyle='--', label='LiveOcean bottom 14.6%'
)

ax_ts.set_ylabel('Hypoxic area (km²)')
ax_ts.set_title('Daily hypoxic area (DO ≤ 2 mg/L)')
ax_ts.legend(loc='upper right', ncol=3)
ax_ts.grid(True, alpha=0.3)

ax_ts.xaxis.set_major_locator(mdates.MonthLocator())
ax_ts.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
ax_ts.set_xlim(time[0], time[-1])

# Animated vertical date marker
time_marker = ax_ts.axvline(
    time[0],
    color='black',
    linestyle='-',
    linewidth=2
)

# Moving date label
date_label = ax_ts.text(
    0.01, 0.90, '',
    transform=ax_ts.transAxes,
    ha='left',
    va='top'
)

# ------------------------------------------------------------
# Common colorbar
# ------------------------------------------------------------

cbar = fig.colorbar(
    pcm2,
    cax=cax
)

cbar.set_label('DO (mg/L)')

# Keep latitude labels only on the leftmost map
for ax in axes[1:]:
    ax.set_ylabel('')
    ax.tick_params(axis='y', labelleft=False)

# ============================================================
# Animation function
# ============================================================

def update(frame):

    # Update LiveOcean bottom 14.6%
    pcm1.set_array(
        np.ma.masked_invalid(DO_LO_plot[frame, :, :]).ravel()
    )

    # Update LiveOcean bottom cell
    pcm2.set_array(
        np.ma.masked_invalid(DO_LO_bot_plot[frame, :, :]).ravel()
    )
    
    # Move the time-series marker to the current animation date
    current_time = time[frame]

    time_marker.set_xdata([current_time, current_time])
    date_label.set_text(current_time.strftime('%Y-%m-%d'))

    return pcm1, pcm2, time_marker, date_label


# ============================================================
# Create animation
# ============================================================

print('Creating LiveOcean animation...')

ani = FuncAnimation(
    fig,
    update,
    frames=len(time),
    interval=150,      # milliseconds between frames
    blit=False
)

ani.save(
    out_dir / 'daily_DO_botcell_vs_bot146_LiveOcean.mp4',
    writer='ffmpeg',
    fps=6,
    dpi=200
)

# ============================================================
# Create figure SALISHSEACAST
# ============================================================

fig = plt.figure(figsize=(18, 10))

gs = fig.add_gridspec(
    2, 3,
    width_ratios=[1, 1, 0.045],
    height_ratios=[1, 3],
    hspace=0.25,
    wspace=0.05
)

# Time series spans all three columns
ax_ts = fig.add_subplot(gs[0, :])

# Map panels
axes = [
    fig.add_subplot(gs[1, 0]),
    fig.add_subplot(gs[1, 1]),
]

# Dedicated colorbar axis
cax = fig.add_subplot(gs[1, 2])
# ------------------------------------------------------------
# Initial frame
# ------------------------------------------------------------

pcm1 = axes[0].pcolormesh(
    lon_SSC,
    lat_SSC,
    DO_SSC_frame,
    shading='auto',
    # cmap='viridis_r',
    # vmin=DO_min,
    # vmax=DO_max,
    cmap=cmap_oxy,
    norm=norm,
)

pcm2 = axes[1].pcolormesh(
    lon_SSC,
    lat_SSC,
    DO_SSC_bot_frame,
    shading='auto',
    # cmap='viridis_r',
    # vmin=DO_min,
    # vmax=DO_max,
    cmap=cmap_oxy,
    norm=norm,
)

pfun.add_coast(axes[0], color='black', linewidth=0.8)
pfun.add_coast(axes[1], color='black', linewidth=0.8)

# ------------------------------------------------------------
# Titles and labels
# ------------------------------------------------------------

axes[0].set_title('SalishSeaCast bottom 14.6%')
axes[1].set_title('SalishSeaCast bottom cell')
for ax in axes:
    ax.set_facecolor('white')
    
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')

    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)

# ------------------------------------------------------------
# Plot hypoxic area time series
# ------------------------------------------------------------

# Use the same dates as the animation frames
time = pd.to_datetime(time_LO)

ax_ts.plot(
    time, hyp_area_SSC_bot_ts, label='SalishSeaCast bottom cell'
)

ax_ts.plot(
    time, hyp_area_SSC_ts, linestyle='--', label='SalishSeaCast bottom 14.6%'
)

ax_ts.set_ylabel('Hypoxic area (km²)')
ax_ts.set_title('Daily hypoxic area (DO ≤ 2 mg/L)')
ax_ts.legend(loc='upper right', ncol=3)
ax_ts.grid(True, alpha=0.3)

ax_ts.xaxis.set_major_locator(mdates.MonthLocator())
ax_ts.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
ax_ts.set_xlim(time[0], time[-1])

# Animated vertical date marker
time_marker = ax_ts.axvline(
    time[0],
    color='black',
    linestyle='-',
    linewidth=2
)

# Moving date label
date_label = ax_ts.text(
    0.01, 0.90, '',
    transform=ax_ts.transAxes,
    ha='left',
    va='top'
)

# ------------------------------------------------------------
# Common colorbar
# ------------------------------------------------------------

cbar = fig.colorbar(
    pcm2,
    cax=cax
)

cbar.set_label('DO (mg/L)')

# Keep latitude labels only on the leftmost map
for ax in axes[1:]:
    ax.set_ylabel('')
    ax.tick_params(axis='y', labelleft=False)

# ============================================================
# Animation function
# ============================================================

def update(frame):

    # Update SalishSeaCast bottom 14.6%
    pcm1.set_array(
        np.ma.masked_invalid(DO_SSC_plot[frame, :, :]).ravel()
    )

    # Update SalishSeaCast bottom cell
    pcm2.set_array(
        np.ma.masked_invalid(DO_SSC_bot_plot[frame, :, :]).ravel()
    )
    
    # Move the time-series marker to the current animation date
    current_time = time[frame]

    time_marker.set_xdata([current_time, current_time])
    date_label.set_text(current_time.strftime('%Y-%m-%d'))

    return pcm1, pcm2, time_marker, date_label


# ============================================================
# Create animation
# ============================================================

print('Creating SalishSeaCast animation...')

ani = FuncAnimation(
    fig,
    update,
    frames=len(time),
    interval=150,      # milliseconds between frames
    blit=False
)

ani.save(
    out_dir / 'daily_DO_botcell_vs_bot146_SalishSeaCast.mp4',
    writer='ffmpeg',
    fps=6,
    dpi=200
)