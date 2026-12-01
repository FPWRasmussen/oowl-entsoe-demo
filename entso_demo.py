"""Data readers and map drawing for `entso_oowl_demo.ipynb`. The OOWL calls stay in the notebook.

Downloads are kept in `data/` next to this file and fetched again only if missing.
"""

from __future__ import annotations

import io
import urllib.request
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgb
import numpy as np
import pandas as pd
import shapely
from IPython.display import Markdown, display
import tifffile
import xarray as xr

CACHE = Path(__file__).resolve().parent / "data"
METRIC = "EPSG:3035"  # metres, the frame OOWL's catalogue and these maps use

# Cerema for the French ministry of energy, offshore wind farms and zones (Licence Ouverte 2.0)
FRENCH_FARMS = "https://geolittoral.din.developpement-durable.gouv.fr/telechargement/couches_sig/parc_emr_et_zones_dev_EPSG2154.zip"
# The zones of the ministerial decision of 17 October 2024, lon and lat (Licence Ouverte 2.0)
FRENCH_ZONES = "https://geolittoral.din.developpement-durable.gouv.fr/telechargement/emr/coordonnees_zones_eoliennes.xlsx"
LAND = "https://naciscdn.org/naturalearth/10m/physical/ne_10m_land.zip"  # Natural Earth, public domain
# EMODnet Bathymetry DTM, mean depth, at a quarter of the native resolution (CC BY 4.0)
DEPTH = ("https://ows.emodnet-bathymetry.eu/wcs?service=WCS&version=2.0.1&request=GetCoverage&coverageId=emodnet__mean"
         "&subset=Lat({s},{n})&subset=Long({w},{e})&format=image/tiff&scalefactor=0.25")
STEP = 1.0 / 240.0  # deg, EMODnet's cell at that resolution

# PECD 4.2 offshore zones (ENTSO-E), longitude and latitude
PECD_ZONES = {"FR01_OFF": [
    (3.05406, 42.87179), (3.06038, 42.91960), (3.03409, 42.93437), (3.04285, 42.96796), (3.03164, 42.96250),
    (3.07069, 43.01190), (3.06519, 43.01933), (3.08674, 43.05933), (3.13625, 43.12839), (3.20252, 43.18574),
    (3.21154, 43.19425), (3.34156, 43.26818), (3.34691, 43.27098), (3.42696, 43.29054), (3.48223, 43.27347),
    (3.50944, 43.28344), (3.50700, 43.26767), (3.63722, 43.38055), (3.71533, 43.39846), (3.90577, 43.51790),
    (4.00984, 43.55248), (4.07046, 43.32058), (3.70812, 43.00905), (3.65326, 42.82015), (3.75637, 42.69544),
    (3.23617, 42.44849), (3.17774, 42.43430), (3.17097, 42.43784), (3.15537, 42.47771), (3.13370, 42.48157),
    (3.13076, 42.48501), (3.13613, 42.49992), (3.12306, 42.50519), (3.14215, 42.51592), (3.09889, 42.52239),
    (3.04441, 42.58619), (3.03387, 42.67273)]}

LAND_COLOUR, SEA, INK = "#e9e6df", "#f4f8fb", "#2b2b2b"
COLOURS = ["#264653", "#e76f51", "#2a9d8f", "#9b2c4a", "#e9c46a", "#f4a261"]

warnings.simplefilter("ignore")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", *plt.rcParams["font.sans-serif"]],
                     "font.size": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "figure.dpi": 150})


def fetch(url: str, name: str) -> Path:
    """*url* saved as `data/<name>`, downloaded only once."""
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        path.write_bytes(data)
    return path


def from_lonlat(points) -> shapely.Polygon:
    """A polygon from (lon, lat) points, in metres."""
    return gpd.GeoSeries([shapely.Polygon(points)], crs="EPSG:4326").to_crs(METRIC).iloc[0]


def pecd_zone(code: str) -> shapely.Polygon:
    """A PECD 4.2 offshore zone (`PECD_ZONES`), in metres."""
    return from_lonlat(PECD_ZONES[code])


def french_outlines() -> gpd.GeoSeries:
    """Dieppe-Le Tréport and the Fécamp Grand Large zone as the French ministry publishes them, in metres."""
    farms = gpd.read_file(fetch(FRENCH_FARMS, "french_offshore_wind.zip")).set_index("Site").to_crs(METRIC)
    zones = pd.read_excel(fetch(FRENCH_ZONES, "french_offshore_wind_zones.xlsx"), sheet_name="Horizon 10 ans",
                          header=None, skiprows=5, usecols=[0, 1, 2]).dropna()
    fgl = zones[zones[0].str.startswith("FP_")]  # Fécamp Grand Large
    return gpd.GeoSeries({"Dieppe-Le Tréport": farms.geometry["Dieppe Le Tréport"],
                          "Fécamp Grand Large": from_lonlat(fgl[[1, 2]].astype(float).values)}, crs=METRIC)


def land(near, reach_m: float = 1e5):
    """Land (Natural Earth 1:10m) within *reach_m* of *near*, in metres."""
    reach = near.buffer(reach_m)
    box = tuple(gpd.GeoSeries([reach], crs=METRIC).to_crs("EPSG:4326").total_bounds)
    shapes = gpd.read_file(fetch(LAND, "ne_10m_land.zip"), bbox=box).clip(box).to_crs(METRIC)
    return shapely.union_all(shapely.make_valid(shapes.geometry.values)).intersection(reach)


def depth(west: float, east: float, south: float, north: float) -> xr.DataArray:
    """EMODnet water depth [m] (positive down, land negative) between these longitudes and latitudes [deg]."""
    url = DEPTH.format(w=west, e=east, s=south, n=north)
    tiff = tifffile.TiffFile(io.BytesIO(fetch(url, f"emodnet_{west}_{east}_{south}_{north}.tif").read_bytes()))
    values = tiff.pages[0].asarray().astype(np.float32)
    dx, _, _, x0, _, dy, _, y0 = tiff.pages[0].tags["ModelTransformationTag"].value[:8]
    values[values < -1e30] = np.nan
    lon = x0 + (np.arange(values.shape[1]) + 0.5) * dx  # cell centres
    lat = y0 + (np.arange(values.shape[0]) + 0.5) * dy
    return xr.DataArray(-values[::-1], coords={"lat": lat[::-1], "lon": lon}, dims=("lat", "lon"), name="depth")


def sea_between(da: xr.DataArray, low: float, high: float):
    """The sea *low* to *high* metres deep, as one shape in metres (the depth grid's cells, merged)."""
    x = np.round(np.r_[da.lon.values - STEP / 2, da.lon.values[-1] + STEP / 2], 9)
    y = np.round(np.r_[da.lat.values - STEP / 2, da.lat.values[-1] + STEP / 2], 9)
    inside = np.pad(((da.values >= low) & (da.values < high)).astype(np.int8), ((0, 0), (1, 1)))
    runs = np.diff(inside, axis=1)
    boxes = [shapely.box(x[a], y[j], x[b], y[j + 1]) for j in range(len(y) - 1)
             for a, b in zip(np.flatnonzero(runs[j] == 1), np.flatnonzero(runs[j] == -1))]
    return shapely.make_valid(gpd.GeoSeries([shapely.union_all(boxes)], crs="EPSG:4326").to_crs(METRIC).iloc[0])


def largest(geometry):
    """The largest polygon of *geometry*."""
    return max(getattr(geometry, "geoms", [geometry]), key=lambda g: g.area if g.geom_type == "Polygon" else 0)


def _lonlat(shape) -> gpd.GeoSeries:
    return gpd.GeoSeries([shape], crs=METRIC).to_crs("EPSG:4326")


def draw_map(ax, land_shape, around, margin_km: float = 3.0, title: str = "") -> None:
    """A map of the sea and *land_shape* around the shapes *around*, in longitude and latitude."""
    x0, y0, x1, y1 = shapely.union_all(list(around)).buffer(margin_km * 1e3).bounds
    lon0, lat0, lon1, lat1 = _lonlat(shapely.box(x0, y0, x1, y1)).total_bounds
    ax.set_facecolor(SEA)
    _lonlat(land_shape).plot(ax=ax, color=LAND_COLOUR, edgecolor="#8a8a8a", linewidth=0.3, add_labels=False)
    ax.set(xlim=(lon0, lon1), ylim=(lat0, lat1), aspect=1 / np.cos(np.deg2rad((lat0 + lat1) / 2)))
    ax.xaxis.set_major_formatter(lambda v, _: f"{abs(v):.1f}°{'E' if v >= 0 else 'W'}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}°N")
    ax.locator_params(nbins=4)
    ax.set_title(title, loc="left")


def draw_outline(ax, shape, colour=INK, label=None) -> None:
    _lonlat(shape).boundary.plot(ax=ax, color=colour, linewidth=1.0, add_labels=False)
    if label:
        ax.plot([], [], color=colour, label=label)


def draw_name(ax, shape, text) -> None:
    """*text* written inside *shape*."""
    point = _lonlat(shape.representative_point()).iloc[0]
    ax.annotate(text, (point.x, point.y), ha="center", va="center", fontsize=8, fontweight="bold", color=INK, zorder=4)


def draw_farm(ax, outline, farm=None, colour=INK, label=None) -> None:
    """A farm's outline and, if given, its OOWL turbines."""
    _lonlat(outline).plot(ax=ax, facecolor=colour, alpha=0.2, edgecolor="none", add_labels=False)
    draw_outline(ax, outline, colour)
    if farm is not None:
        points = gpd.GeoSeries(gpd.points_from_xy(farm.x, farm.y), crs=METRIC).to_crs("EPSG:4326")
        ax.scatter(points.x, points.y, s=3, color=colour, linewidths=0, zorder=3)
        if label:
            ax.scatter([], [], s=15, color=colour, label=label)


def draw_sea(ax, shape, colour, label) -> None:
    """Shade a stretch of sea, see-through so the depth bands still show, with a darker edge."""
    edge = np.array(to_rgb(colour)) * 0.6
    _lonlat(shape).plot(ax=ax, facecolor=colour, alpha=0.55, edgecolor="none", zorder=0.8, add_labels=False)
    _lonlat(shape).boundary.plot(ax=ax, color=edge, linewidth=1.0, zorder=1.5, add_labels=False)
    ax.fill([], [], facecolor=colour, alpha=0.55, edgecolor=edge, label=label)


def draw_line(ax, line, colour, label) -> None:
    """A dashed line, such as a distance from shore."""
    _lonlat(line).plot(ax=ax, color=colour, linewidth=1.0, linestyle="--", zorder=1.5, add_labels=False)
    ax.plot([], [], "--", color=colour, label=label)


DEPTH_BANDS = [0, 20, 40, 60, 100, 200, 500, 1000]  # m


def draw_depth(ax, da: xr.DataArray, labelled=(20, 40, 60, 200)) -> None:
    """The water depth in bands (`DEPTH_BANDS`), with a colour bar, grey contours at the band edges and a few labels."""
    sea = da.where(da > 0).sel(lon=slice(*ax.get_xlim()), lat=slice(*ax.get_ylim()))  # the map's frame only
    colours = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.08, 0.95, len(DEPTH_BANDS) - 1)))
    shading = ax.pcolormesh(sea.lon, sea.lat, sea, cmap=colours, norm=BoundaryNorm(DEPTH_BANDS, colours.N),
                            shading="nearest", zorder=0.5, rasterized=True)
    lines = ax.contour(sea.lon, sea.lat, sea, levels=DEPTH_BANDS[1:-1], colors="#555555", linewidths=0.5,
                       zorder=1.6)  # above the hatching
    for label in ax.clabel(lines, levels=list(labelled), fmt="%d m", fontsize=6.5, colors=INK):
        label.set_zorder(4)
    bar = ax.figure.colorbar(shading, cax=ax.inset_axes([1.03, 0, 0.035, 1]), label="water depth [m]")
    bar.set_ticks(DEPTH_BANDS)


def draw_curves(turbines: dict) -> None:
    """Power and thrust coefficient against wind speed, side by side, for *turbines* (label -> OOWL turbine)."""
    fig, (power, thrust) = plt.subplots(1, 2, figsize=(8, 2.8))
    speed = np.linspace(0, 30, 601)
    for (label, turbine), colour in zip(turbines.items(), COLOURS[2:]):
        specific = turbine.rated_power / (np.pi * turbine.rotor_diameter ** 2 / 4)
        power.plot(speed, turbine.power(speed) / 1e6, color=colour, label=f"{label} ({specific:.0f} W/m²)")
        thrust.plot(speed, turbine.ct(speed), color=colour)
    power.set(xlabel="wind speed [m/s]", ylabel="power [MW]")
    thrust.set(xlabel="wind speed [m/s]", ylabel="C_T [-]", ylim=(0, 1))
    thrust.legend(*power.get_legend_handles_labels(), loc="upper right")  # the empty corner of the C_T panel
    fig.tight_layout()
    plt.show()


def numbers(farms: dict, given: dict) -> None:
    """Show two tables per case: what the user gave OOWL, and what OOWL worked out (what ENTSO-E counts per farm).

    *farms*: name -> (outline, OOWL farm, turbine), *given*: name -> what the user gave.
    """
    you_give = pd.DataFrame({"you give": pd.Series(given)})
    works_out = pd.DataFrame.from_dict({name: {"turbines": farm.n_turbines, "turbine": turbine.name,
                                               "MW": farm.n_turbines * turbine.rated_power / 1e6,
                                               "km²": outline.area / 1e6,
                                               "MW/km²": farm.n_turbines * turbine.rated_power / outline.area,
                                               "spacing [D]": farm.mean_spacing() / turbine.rotor_diameter}
                                        for name, (outline, farm, turbine) in farms.items()}, orient="index").round(1)
    display(Markdown("**You give**"), you_give, Markdown("**OOWL works out**"), works_out)
