"""
west_rapti — tested, importable helpers for the WA+ labs (basin set in the notebooks).
Keep reusable logic here; notebooks import it so every team runs the SAME code.
Verified with pysheds 0.5 on numpy 2 (via the np.in1d shim below), rioxarray,
pyproj. Runs on Colab's default Python 3.13 + NumPy 2 — do NOT downgrade NumPy.
No GDAL CLI needed.
"""
import json, os, shutil
import pandas as pd
import numpy as np
import rioxarray
import xarray as xr
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from pyproj import Transformer

# NumPy 2 removed np.in1d, but pysheds 0.5 still calls it during flow routing.
# Restore it as an alias so Lab 1 delineation runs on Colab's native NumPy 2 —
# this is why the labs no longer pin numpy<2 (that build breaks on Python 3.13).
if not hasattr(np, "in1d"):
    np.in1d = np.isin

# NOTE: pysheds is imported lazily inside delineate()/suggest_outlet() so that
# Labs 2-6 can `import waplus` without pysheds installed (only Lab 1 needs it).


def reproject_dem(dem_in="hydrosheds_dem.tif", utm="EPSG:32644", res=30, out="dem_utm.tif"):
    """Reproject any-CRS DEM to UTM at `res` metres. Returns the output path."""
    da = rioxarray.open_rasterio(dem_in, masked=True).squeeze("band", drop=True)
    da = da.rio.reproject(utm, resolution=res, resampling=Resampling.bilinear)
    if np.issubdtype(np.dtype(da.encoding.get("dtype", "float32")), np.integer):
        da.rio.write_nodata(-32768, encoded=True, inplace=True)   # integer DEM without a nodata value (e.g. geemap int16)
    da.rio.to_raster(out)
    return out


def gauge_to_utm(lon, lat, utm="EPSG:32644"):
    """Outlet gauge lon/lat (degrees) -> projected (x, y) metres."""
    return Transformer.from_crs("EPSG:4326", utm, always_xy=True).transform(lon, lat)


# Hydrological conditioning + flow routing is the slow part of delineation. It is cached
# per DEM file (keyed on path + modification time), so the interactive Delineate button,
# suggest_outlet() and check_conditioning() only compute it once per DEM.
_HYDRO_CACHE = {}

def _conditioned(dem_utm, fill=True):
    """Fill pits -> fill depressions -> resolve flats, then D8 flow direction + accumulation.
    Cached per (file, mtime, fill). fill=False skips conditioning (teaching demo only)."""
    from pysheds.grid import Grid   # lazy: only Lab 1 needs pysheds
    key = (os.path.abspath(dem_utm), os.path.getmtime(dem_utm), bool(fill))
    if key not in _HYDRO_CACHE:
        grid = Grid.from_raster(dem_utm)
        dem = grid.read_raster(dem_utm)
        if fill:
            flooded = grid.fill_depressions(grid.fill_pits(dem))
            inflated = grid.resolve_flats(flooded)
        else:
            flooded = inflated = dem
        fdir = grid.flowdir(inflated)
        acc = grid.accumulation(fdir)
        _HYDRO_CACHE[key] = dict(grid=grid, dem=dem, flooded=flooded, inflated=inflated,
                                 fdir=fdir, acc=acc, extent=grid.extent)
    return _HYDRO_CACHE[key]


def delineate(dem_utm="dem_utm.tif", gauge_lon=None, gauge_lat=None,
              utm="EPSG:32644", acc_min=3000, out="basin_mask_30m.tif", fill=True):
    """
    Delineate the basin draining to the outlet gauge, on the hydrologically conditioned
    (filled) DEM. Returns a dict with the intermediate arrays (for plotting), the mask path,
    and `mask` — the basin as a full-DEM-extent 0/1 array (the file at `out` is clipped to
    the basin, as before). fill=False delineates on the raw DEM (teaching demo only).
    """
    c = _conditioned(dem_utm, fill)
    grid, fdir, acc = c["grid"], c["fdir"], c["acc"]
    gx, gy = gauge_to_utm(gauge_lon, gauge_lat, utm)
    streams = acc > acc_min
    if not np.asarray(streams).any():
        raise ValueError(f"No cell has more than acc_min={acc_min} upstream cells"
                         + ("" if fill else " (raw DEM: sinks break the stream network)")
                         + " — lower acc_min, or check the DEM.")
    xs, ys = grid.snap_to_mask(streams, (gx, gy))
    catch = grid.catchment(x=xs, y=ys, fdir=fdir, xytype="coordinate")
    mask = np.asarray(catch).astype("uint8")
    if int(mask.sum()) == 0:
        raise RuntimeError("No basin found — lower acc_min, or check the gauge is inside the DEM.")
    grid.clip_to(catch)
    grid.to_raster(grid.view(catch, dtype="uint8"), out)
    grid.viewfinder = c["dem"].viewfinder     # un-clip the cached grid for the next call
    return dict(dem=np.asarray(c["dem"]), fdir=np.asarray(fdir), acc=np.asarray(acc),
                extent=c["extent"], gauge=(gx, gy), snap=(xs, ys), mask_path=out, mask=mask)


def check_conditioning(dem_utm="dem_utm.tif", filled_out=None, band=1):
    """
    Verify the DEM that delineate() routes on is hydrologically clean.
    Re-uses delineate()'s own conditioning (cached), then checks it independently with a
    morphological-reconstruction fill (scikit-image): re-filling a clean DEM changes nothing.
    Returns dict(cells, filled_cells, filled_pct, max_fill_m, sinks_before, sinks_after,
    no_flowdir_cells, depth). no_flowdir_cells ignores cells within `band` of nodata or the
    DEM edge (those legitimately drain out of the domain). Optionally writes the filled DEM.
    """
    c = _conditioned(dem_utm, True)
    z = np.asarray(c["dem"], dtype="float64")
    nod = c["dem"].nodata
    nmask = ~np.isfinite(z) | ((z == nod) if nod is not None else False)
    flooded = np.asarray(c["flooded"], dtype="float64")
    inflated = np.asarray(c["inflated"], dtype="float64")
    depth = np.where(nmask, 0.0, flooded - z)

    def _residual(a):
        try:
            from skimage.morphology import reconstruction
        except ImportError:
            return None
        work = np.where(nmask, np.nanmin(a[~nmask]) - 1.0, a)
        seed = np.where(nmask, work, work.max())
        seed[0, :], seed[-1, :], seed[:, 0], seed[:, -1] = work[0, :], work[-1, :], work[:, 0], work[:, -1]
        r = reconstruction(seed, work, method="erosion") - work
        return int(((r > 1e-3) & ~nmask).sum())

    near = nmask.copy()                          # dilate nodata by `band` cells (8-neighbour)
    for _ in range(band):
        pad = np.pad(near, 1, constant_values=False)
        near = near | np.logical_or.reduce([pad[1 + dy:pad.shape[0] - 1 + dy, 1 + dx:pad.shape[1] - 1 + dx]
                                            for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    near[:band, :] = near[-band:, :] = True
    near[:, :band] = near[:, -band:] = True
    fdir = np.asarray(c["fdir"])
    stats = dict(cells=int((~nmask).sum()),
                 filled_cells=int((depth > 1e-6).sum()),
                 filled_pct=round(float(100 * (depth > 1e-6).sum() / max(1, (~nmask).sum())), 3),
                 max_fill_m=round(float(depth.max()), 2),
                 sinks_before=_residual(z), sinks_after=_residual(inflated),
                 no_flowdir_cells=int(((fdir <= 0) & ~nmask & ~near).sum()),
                 depth=depth)
    if filled_out:
        c["grid"].to_raster(c["flooded"], filled_out)
    return stats


def build_wa_grid(dem_utm="dem_utm.tif", wa_res=300, utm="EPSG:32644", out="gridspec.json", te=None):
    """Define the canonical WA+ grid (snap DEM bounds to wa_res). SHARE with all teams.
    te=[xmin, ymin, xmax, ymax] pins the grid to a fixed extent instead (e.g. to keep an
    existing grid when the DEM covers only the basin) — it must be a multiple of wa_res."""
    if te is None:
        minx, miny, maxx, maxy = rioxarray.open_rasterio(dem_utm).rio.bounds()
    else:
        minx, miny, maxx, maxy = [float(v) for v in te]
    xmin = np.floor(minx / wa_res) * wa_res; ymin = np.floor(miny / wa_res) * wa_res
    xmax = np.ceil(maxx / wa_res) * wa_res;  ymax = np.ceil(maxy / wa_res) * wa_res
    gs = dict(crs=utm, res=wa_res, te=[float(xmin), float(ymin), float(xmax), float(ymax)],
              width=int((xmax - xmin) / wa_res), height=int((ymax - ymin) / wa_res))
    json.dump(gs, open(out, "w"), indent=2)
    return gs


def warp_mask(mask30="basin_mask_30m.tif", gridspec=None, utm="EPSG:32644",
              tif="basin_mask_300m.tif", nc="basin_mask.nc"):
    """Warp the 30 m mask onto the canonical grid; write GeoTIFF + NetCDF. Returns the DataArray."""
    tr = from_origin(gridspec["te"][0], gridspec["te"][3], gridspec["res"], gridspec["res"])
    m = rioxarray.open_rasterio(mask30).squeeze("band", drop=True)
    m300 = m.rio.reproject(utm, transform=tr, shape=(gridspec["height"], gridspec["width"]),
                           resampling=Resampling.nearest)
    m300.rio.to_raster(tif)
    m300.name = "basin_mask"
    m300.to_netcdf(nc)
    return m300


def write_basin(out="basin_config.json", name="West_Rapti", hydroyear=10):
    """Write the BASIN skeleton (placeholder data-cube paths, filled across the week)."""
    BASIN = {
        "name": name, "hydroyear": hydroyear, "chunksize": 1000, "unit_conversion": 1e3,
        "gis_data": {"basin_mask": "basin_mask.nc", "dem": "dem_utm.tif",
                     "aeisw": None, "population": None, "wpl": None, "environ_water_req": None},
        "data_cube": {"monthly": {k: None for k in
            ["p","et","etref","i","nrd","lai","ndm","sro","etincr","etrain","perc"]}}}
    json.dump(BASIN, open(out, "w"), indent=2)
    return BASIN


def suggest_outlet(dem_utm="dem_utm.tif", utm="EPSG:32644"):
    """
    Suggest an outlet: the point where the largest river LEAVES the DEM.
    Returns {lon, lat, x, y, acc}. Use it if you don't have a gauge coordinate,
    or to sanity-check one. Paste lon/lat into GAUGE_LON, GAUGE_LAT.
    """
    c = _conditioned(dem_utm, True)
    grid, acc = c["grid"], np.asarray(c["acc"])
    edge = np.zeros(acc.shape, bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True   # domain boundary
    r, c = np.unravel_index(np.argmax(np.where(edge, acc, -1)), acc.shape)
    x, y = grid.affine * (c + 0.5, r + 0.5)
    lon, lat = Transformer.from_crs(utm, "EPSG:4326", always_xy=True).transform(x, y)
    return {"lon": round(float(lon), 5), "lat": round(float(lat), 5),
            "x": float(x), "y": float(y), "acc": float(acc[r, c])}


def save_outputs(files, out_dir):
    """Copy the given output files to out_dir (e.g. a Drive folder) so they
    survive a Colab disconnect and feed the next lab. Returns what was saved."""
    os.makedirs(out_dir, exist_ok=True)
    saved = []
    for f in files:
        if os.path.exists(f):
            shutil.copy(f, out_dir); saved.append(os.path.basename(f))
    return saved


def load_inputs(files, in_dir):
    """Copy files from in_dir into the working dir if not already present.
    Use at the top of a later lab to pull the previous lab's outputs. Returns what was pulled."""
    got = []
    for f in files:
        src = os.path.join(in_dir, f)
        if os.path.exists(src) and not os.path.exists(f):
            shutil.copy(src, f); got.append(f)
    return got


# ============================ Lab 2 helpers ============================
def lonlat_bbox(gridspec, pad=0.02):
    """Return [W, S, E, N] in degrees for the canonical grid (for GEE filtering/clip)."""
    xmin, ymin, xmax, ymax = gridspec["te"]
    tr = Transformer.from_crs(gridspec["crs"], "EPSG:4326", always_xy=True)
    lons, lats = [], []
    for x in (xmin, xmax):
        for y in (ymin, ymax):
            lo, la = tr.transform(x, y); lons.append(lo); lats.append(la)
    return [min(lons)-pad, min(lats)-pad, max(lons)+pad, max(lats)+pad]


def regrid(src, gridspec, resampling="bilinear"):
    """Reproject a raster (path or DataArray, any #bands) onto the canonical WA+ grid.

    Reads files with masked=True so a GeoTIFF's declared nodata becomes NaN, and
    scrubs any non-finite sentinel (geemap/EE writes masked pixels as +/-inf or a
    float-min fill for MODIS/WaPOR exports). Without this, those sentinels survive
    the reprojection and poison basin means (the classic 'ET = -inf' at closure).
    Integer rasters (e.g. land-cover class maps) keep their integer dtype, but an
    out-of-range inherited nodata is normalised so the reproject cannot overflow.
    """
    da = rioxarray.open_rasterio(src, masked=True) if isinstance(src, str) else src
    if np.issubdtype(da.dtype, np.floating):
        da = da.where(np.isfinite(da))
        nodata = np.nan
    else:
        # Integer raster (e.g. a class map). A downloaded map often carries an int32-min
        # nodata (-2147483648); when the array has been recast to int16 (WA+ land use), even
        # READING .rio.nodata raises OverflowError, and reproject would too. So strip any
        # inherited nodata/_FillValue without touching the throwing getter, then set a safe
        # in-range fill (0 = background for the WA+ land-use codes 1..9).
        da = da.copy()
        for holder in (da.attrs, da.encoding):
            holder.pop("_FillValue", None); holder.pop("nodata", None)
        try:
            da = da.rio.write_nodata(None)
        except Exception:
            pass
        nodata = 0
        da = da.rio.write_nodata(nodata)
    tr = from_origin(gridspec["te"][0], gridspec["te"][3], gridspec["res"], gridspec["res"])
    out = da.rio.reproject(gridspec["crs"], transform=tr,
                           shape=(gridspec["height"], gridspec["width"]),
                           resampling=getattr(Resampling, resampling),
                           nodata=nodata)
    if np.issubdtype(out.dtype, np.floating):
        out = out.where(np.isfinite(out))
    return out


def tif_stack_to_nc(tif, name, dates, gridspec, nc=None, resampling="bilinear"):
    """Multiband GeoTIFF (band = month) -> monthly DataArray on the WA+ grid with a time axis.

    Tolerates an off-by-one between the raster's band count and `dates`: some products
    return one extra month (e.g. WaPOR AETI includes the END month while DATES excludes
    it), so both the bands and the dates are trimmed to the shorter length instead of
    raising a coordinate-size mismatch.
    """
    import pandas as pd
    dates = pd.to_datetime(list(dates))
    da = regrid(tif, gridspec, resampling)
    n = min(int(da.sizes["band"]), len(dates))
    da = da.isel(band=slice(0, n)).rename({"band": "time"}).assign_coords(time=dates[:n])
    da.name = name
    da.rio.write_crs(gridspec["crs"], inplace=True)
    if nc:
        da.to_netcdf(nc)
    return da


def glacier_mask_from_vector(vector_path, gridspec, out_nc=None, where=None):
    """
    Rasterise a real glacier-outline vector (RGI / GLIMS / ICIMOD shapefile or GeoJSON)
    onto the WA+ grid -> a 0/1 glacier mask DataArray. Polygons are reprojected to the
    grid CRS first. `where`: optional (column, min_value) to drop tiny glaciers,
    e.g. ("area_km2", 0.05). Feed the result to snow_module(..., glacier=mask).
    """
    import geopandas as gpd
    from rasterio.features import rasterize
    gdf = gpd.read_file(vector_path)
    if where is not None:
        col, vmin = where
        if col in gdf.columns:
            gdf = gdf[gdf[col] >= vmin]
    gdf = gdf.to_crs(gridspec["crs"])
    xmin, ymin, xmax, ymax = gridspec["te"]; res = gridspec["res"]
    w, h = int(gridspec["width"]), int(gridspec["height"])
    transform = from_origin(xmin, ymax, res, res)
    arr = rasterize(((geom, 1) for geom in gdf.geometry if geom is not None),
                    out_shape=(h, w), transform=transform, fill=0, dtype="int16", all_touched=True)
    xs = xmin + (np.arange(w) + 0.5) * res
    ys = ymax - (np.arange(h) + 0.5) * res
    da = xr.DataArray(arr, dims=("y", "x"), coords={"y": ys, "x": xs}, name="glacier")
    da.rio.write_crs(gridspec["crs"], inplace=True)
    if out_nc:
        da.to_netcdf(out_nc)
    return da


def dekads_to_monthly(src_tif, out_tif, n_months, how="sum"):
    """
    Aggregate a chronological multi-band dekadal GeoTIFF (e.g. WaPOR L1-NPP-D over
    a whole-month range: 3 dekads per month) into an n_months-band GeoTIFF.
    Bands are split into n_months contiguous groups and summed (or averaged).
    Used by the NDM_SOURCE='wapor' path in Lab 2.
    """
    da = rioxarray.open_rasterio(src_tif, masked=True)          # (band, y, x)
    nb = int(da.sizes["band"])
    edges = np.linspace(0, nb, n_months + 1).astype(int)
    parts = []
    for k in range(n_months):
        sl = da.isel(band=slice(edges[k], edges[k + 1]))
        parts.append(sl.sum("band") if how == "sum" else sl.mean("band"))
    stack = xr.concat(parts, dim="band").assign_coords(band=np.arange(1, n_months + 1))
    try:
        stack.rio.write_crs(da.rio.crs, inplace=True)
    except Exception:
        pass
    stack.rio.to_raster(out_tif)
    return out_tif


def basin_series(da, mask_da, how="mean"):
    """Reduce a (time,y,x) cube to a monthly basin series over mask==1. Returns a pandas Series."""
    ydim, xdim = da.dims[-2], da.dims[-1]
    d = da.where(mask_da == 1).where(np.isfinite(da))   # drop any non-finite sentinel first
    s = d.mean(dim=[ydim, xdim]) if how == "mean" else d.sum(dim=[ydim, xdim])
    return s.to_pandas()


def _station_pixel_values(da, stations, utm):
    import pandas as pd
    tr = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
    xdim, ydim = da.dims[-1], da.dims[-2]
    out = {}
    for _, s in stations.iterrows():
        x, y = tr.transform(s["lon"], s["lat"])
        out[s["id"]] = da.sel({xdim: x, ydim: y}, method="nearest").values
    return pd.DataFrame(out, index=pd.to_datetime(da["time"].values))


def _gauge_xy(stations, utm):
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
    x, y = tr.transform(np.asarray(stations["lon"], float), np.asarray(stations["lat"], float))
    return np.asarray(x, float), np.asarray(y, float)


def _idw(gx, gy, gf, X, Y, power=2.0):
    """Inverse-distance interpolation of gauge factors gf at (gx,gy) onto grid (X,Y)."""
    num = np.zeros_like(X, float); den = np.zeros_like(X, float)
    for xi, yi, fi in zip(gx, gy, gf):
        if not np.isfinite(fi):
            continue
        w = 1.0 / np.power((X - xi) ** 2 + (Y - yi) ** 2 + 1.0, power / 2.0)
        num += w * fi; den += w
    return np.divide(num, den, out=np.ones_like(X), where=den > 0)


def _apply_factor_field(P_da, stations, fac, utm, fmin, fmax, idw_power):
    """IDW the per-gauge per-month factor array (ngauge x 12) onto the grid and apply by month."""
    yd, xd = P_da.dims[-2], P_da.dims[-1]
    gx, gy = _gauge_xy(stations, utm)
    X, Y = np.meshgrid(P_da[xd].values, P_da[yd].values)
    Fm = {m: np.clip(_idw(gx, gy, fac[:, m - 1], X, Y, idw_power), fmin, fmax) for m in range(1, 13)}
    out = P_da.copy()
    mon = pd.DatetimeIndex(P_da["time"].values).month
    for ti in range(P_da.sizes["time"]):
        out[ti] = P_da[ti] * Fm[int(mon[ti])]
    return out.rename("P")


def _monthly_factors(sat, obs, ids, min_mm=10.0, fmin=0.25, fmax=4.0):
    """Per-gauge, per-calendar-month factor = sum(obs)/sum(sat) over the record (monthly totals)."""
    fac = np.ones((len(ids), 12))
    for gi, sid in enumerate(ids):
        if sid not in obs.columns:
            continue
        o = obs[sid].reindex(sat.index).values; s = sat[sid].values
        base = np.isfinite(o) & np.isfinite(s) & (o >= min_mm) & (s >= min_mm)
        for m in range(1, 13):
            sel = base & (sat.index.month == m)
            if sel.any() and s[sel].sum() > 0:
                fac[gi, m - 1] = np.clip(o[sel].sum() / s[sel].sum(), fmin, fmax)
            elif base.any() and s[base].sum() > 0:
                fac[gi, m - 1] = np.clip(o[base].sum() / s[base].sum(), fmin, fmax)
    return fac


def _qm_apply(x, sref, gref):
    """Empirical quantile mapping: map values x (satellite) onto the gauge distribution."""
    ss = np.sort(np.asarray(sref, float)[np.isfinite(sref)])
    gg = np.sort(np.asarray(gref, float)[np.isfinite(gref)])
    if len(ss) < 2 or len(gg) < 2:
        return np.asarray(x, float)
    q = np.interp(np.asarray(x, float), ss, np.linspace(0, 1, len(ss)))
    return np.interp(q, np.linspace(0, 1, len(gg)), gg)


def quantile_factors(stations, gauge_daily, sat_daily, min_days=30, fmin=0.25, fmax=4.0):
    """DAILY quantile mapping per gauge per calendar month -> a monthly multiplicative factor
    (sum of QM-corrected daily / sum of raw daily). gauge_daily, sat_daily: daily DataFrames,
    index=date, columns=station id, over the overlap period."""
    stations, gauge_daily, sat_daily = _harmonise_ids(stations, gauge_daily, sat_daily)
    ids = list(stations["id"]); fac = np.ones((len(ids), 12))
    gcols = set(getattr(gauge_daily, "columns", [])); scols = set(getattr(sat_daily, "columns", []))
    for gi, sid in enumerate(ids):
        if sid not in gcols or sid not in scols:
            continue
        common = gauge_daily.index.intersection(sat_daily.index)
        g = gauge_daily[sid].reindex(common).values
        s = sat_daily[sid].reindex(common).values
        mon = pd.DatetimeIndex(common).month
        for m in range(1, 13):
            sel = (mon == m) & np.isfinite(g) & np.isfinite(s)
            if sel.sum() >= min_days and s[sel].sum() > 0:
                corr = _qm_apply(s[sel], s[sel], g[sel])
                fac[gi, m - 1] = np.clip(corr.sum() / s[sel].sum(), fmin, fmax)
    return fac


def _elev_idw_field(stations, fac_m, elev_da, utm, fmin, fmax, idw_power):
    """Per-month factor field = elevation trend of the gauge factors + IDW of the residuals.
    Captures the altitude-driven CHIRPS bias AND the local spatial pattern."""
    gx, gy = _gauge_xy(stations, utm)
    gz = np.asarray(stations["elev"], float)
    yd, xd = elev_da.dims[-2], elev_da.dims[-1]
    X, Y = np.meshgrid(elev_da[xd].values, elev_da[yd].values)
    Z = np.asarray(elev_da.values, float)
    out = {}
    for m in range(1, 13):
        f = fac_m[:, m - 1]
        ok = np.isfinite(f) & np.isfinite(gz)
        if ok.sum() >= 3 and np.ptp(gz[ok]) > 0:                 # elevation trend of the factor
            b, a = np.polyfit(gz[ok], f[ok], 1)
            trend_grid = a + b * Z
            resid = f - (a + b * gz)                              # what elevation doesn't explain
        else:
            trend_grid = np.full(Z.shape, float(np.nanmean(f[ok])) if ok.any() else 1.0)
            resid = f - np.nanmean(f[ok]) if ok.any() else np.zeros_like(f)
        resid_grid = _idw(gx[ok], gy[ok], resid[ok], X, Y, idw_power)   # IDW the residual
        out[m] = np.clip(trend_grid + resid_grid, fmin, fmax)
    return out

def _harmonise_ids(stations, *frames):
    """Gauge ids as TEXT everywhere. dhm_precip.csv stores ids as column NAMES (read back as text) while
    dhm_stations.csv stores them as numbers; without this no gauge matches and every factor stays 1."""
    st = stations.copy(); st["id"] = st["id"].astype(str).str.replace(r"\.0$", "", regex=True)
    out = []
    for f in frames:
        if f is None: out.append(None); continue
        f = f.copy(); f.columns = [str(c).replace(".0", "") if str(c).endswith(".0") else str(c) for c in f.columns]
        out.append(f)
    return (st, *out)


def precip_bias_table(P_da, stations, obs, utm="EPSG:32644", min_mm=10.0):
    """Long table of gauge vs satellite monthly totals per gauge and calendar month:
    gauge, elev, month, obs_mm, sat_mm, ratio (= sum obs / sum sat over the record), n_months."""
    stations, obs = _harmonise_ids(stations, obs)
    sat = _station_pixel_values(P_da, stations, utm)
    rows = []
    for _, s in stations.iterrows():
        sid = s["id"]
        if sid not in obs.columns: continue
        o = obs[sid].reindex(sat.index).values; v = sat[sid].values
        base = np.isfinite(o) & np.isfinite(v) & (o >= min_mm) & (v >= min_mm)
        for m in range(1, 13):
            sel = base & (sat.index.month == m)
            if sel.any():
                rows.append({"gauge": sid, "elev": float(s.get("elev", np.nan)), "month": m,
                             "obs_mm": float(o[sel].sum()), "sat_mm": float(v[sel].sum()),
                             "ratio": float(o[sel].sum() / v[sel].sum()) if v[sel].sum() > 0 else np.nan,
                             "n_months": int(sel.sum())})
    return pd.DataFrame(rows)


def bias_correct_precip(P_da, stations, obs, dem_da=None, utm="EPSG:32644",
                        method="monthly", min_mm=10.0, fmin=0.25, fmax=4.0, idw_power=2.0,
                        gauge_daily=None, sat_daily=None):
    """
    Multiplicative bias correction of a monthly satellite precip cube against sparse gauges.

    method='monthly'  (default): per-CALENDAR-MONTH factor per gauge = sum(obs)/sum(sat), IDW to grid.
    method='annual'   : one factor per gauge (all months pooled), IDW.
    method='quantile' : DAILY empirical quantile mapping (needs gauge_daily + sat_daily over the
                        overlap) -> monthly factor per gauge, IDW to grid. Corrects the intensity
                        distribution, not just the mean; best when the satellite bias is conditional.
    method='elevation': legacy per-timestep ratio-vs-elevation regression (needs dem_da).
    """
    stations, obs, gauge_daily, sat_daily = _harmonise_ids(stations, obs, gauge_daily, sat_daily)
    sat = _station_pixel_values(P_da, stations, utm)
    ids = list(stations["id"])
    yd, xd = P_da.dims[-2], P_da.dims[-1]

    if method == "quantile":
        if gauge_daily is None or sat_daily is None:
            raise ValueError("method='quantile' needs gauge_daily and sat_daily (daily DataFrames).")
        fac = quantile_factors(stations, gauge_daily, sat_daily, fmin=fmin, fmax=fmax)
        return _apply_factor_field(P_da, stations, fac, utm, fmin, fmax, idw_power)

    if method in ("monthly", "annual"):
        fac = _monthly_factors(sat, obs, ids, min_mm, fmin, fmax)
        if method == "annual":
            fac = fac.mean(axis=1, keepdims=True) * np.ones((1, 12))
        return _apply_factor_field(P_da, stations, fac, utm, fmin, fmax, idw_power)

    if method == "elev_idw":
        if dem_da is None:
            raise ValueError("method='elev_idw' needs dem_da (a DEM on the precip grid).")
        fac = _monthly_factors(sat, obs, ids, min_mm, fmin, fmax)
        _dem = dem_da.squeeze(drop=True)
        ref = P_da.isel(time=0)
        if tuple(_dem.shape[-2:]) != tuple(ref.shape[-2:]):
            try: _dem = _dem.rio.write_crs(utm).rio.reproject_match(ref.rio.write_crs(utm))
            except Exception:
                yd, xd = P_da.dims[-2], P_da.dims[-1]
                _dem = _dem.interp({_dem.dims[-1]: ref[xd].values, _dem.dims[-2]: ref[yd].values})
        Fm = _elev_idw_field(stations, fac, _dem, utm, fmin, fmax, idw_power)
        out = P_da.copy(); mon = pd.DatetimeIndex(P_da["time"].values).month
        for ti in range(P_da.sizes["time"]):
            out[ti] = P_da[ti] * Fm[int(mon[ti])]
        return out.rename("P")

    # ---- legacy elevation-regression method ----
    z = stations.set_index("id")["elev"]
    ref = P_da.isel(time=0)
    try: ref = ref.rio.write_crs(utm)
    except Exception: pass
    dref = dem_da.squeeze(drop=True)
    if tuple(dref.shape[-2:]) != tuple(ref.shape[-2:]):
        try: dref = dref.rio.write_crs(utm).rio.reproject_match(ref)
        except Exception:
            dref = dref.interp({dref.dims[-1]: ref[xd].values, dref.dims[-2]: ref[yd].values})
    Z = np.asarray(dref.values, float)
    corr = P_da.copy()
    for ti, t in enumerate(P_da["time"].values):
        t = pd.Timestamp(t); r = {}
        for sid in ids:
            if sid in obs.columns and t in obs.index:
                o = obs.loc[t, sid]; sv = sat.loc[t, sid]
                if np.isfinite(o) and np.isfinite(sv) and sv > 0: r[sid] = o / sv
        zz = np.array([z.get(k, np.nan) for k in r], float); rr = np.array([r[k] for k in r], float)
        ok = np.isfinite(zz) & np.isfinite(rr); zz, rr = zz[ok], rr[ok]
        if len(rr) >= 3 and np.ptp(zz) > 0:
            try: slope, inter = np.polyfit(zz, rr, 1); field = np.clip(inter + slope * Z, fmin, fmax)
            except (np.linalg.LinAlgError, ValueError): field = np.clip(np.full(Z.shape, float(rr.mean())), fmin, fmax)
        elif len(rr) >= 1: field = np.clip(np.full(Z.shape, float(rr.mean())), fmin, fmax)
        else: field = np.ones(Z.shape)
        corr[ti] = P_da[ti] * field
    return corr.rename("P")


def loo_precip(P_da, stations, obs, utm="EPSG:32644", method="monthly", qfac=None,
               min_mm=10.0, fmin=0.25, fmax=4.0, idw_power=2.0):
    """Leave-one-GAUGE-out validation. For method='quantile', pass qfac (from quantile_factors)."""
    stations, obs = _harmonise_ids(stations, obs)
    sat = _station_pixel_values(P_da, stations, utm)
    ids = list(stations["id"])

    if method == "elev_idw":
        gx, gy = _gauge_xy(stations, utm)
        gz = np.asarray(stations["elev"], float)
        fac = _monthly_factors(sat, obs, ids, min_mm, fmin, fmax)
        errs = []
        for hi, hid in enumerate(ids):
            if hid not in obs.columns: continue
            keep = [j for j in range(len(ids)) if j != hi]
            o = obs[hid].reindex(sat.index).values; s2 = sat[hid].values
            for m in range(1, 13):
                f = fac[keep, m - 1]; zk = gz[keep]
                ok = np.isfinite(f) & np.isfinite(zk)
                if ok.sum() >= 3 and np.ptp(zk[ok]) > 0:
                    b, a = np.polyfit(zk[ok], f[ok], 1)
                    trend = a + b * gz[hi]; resid = f - (a + b * zk)
                else:
                    trend = float(np.nanmean(f[ok])) if ok.any() else 1.0; resid = f * 0.0
                rg = float(_idw(gx[keep][ok], gy[keep][ok], resid[ok],
                                np.array([[gx[hi]]]), np.array([[gy[hi]]]), idw_power)[0, 0])
                F = float(np.clip(trend + rg, fmin, fmax))
                sel = (sat.index.month == m) & np.isfinite(o) & (s2 > 0) & (o >= min_mm)
                for k in np.where(sel)[0]:
                    errs.append(s2[k] * F - o[k])
        errs = np.array(errs)
        return {"rmse": float(np.sqrt(np.mean(errs**2))) if errs.size else float("nan"),
                "bias": float(errs.mean()) if errs.size else float("nan"), "n": int(errs.size)}

    if method in ("monthly", "annual", "quantile"):
        gx, gy = _gauge_xy(stations, utm)
        if method == "quantile":
            fac = qfac if qfac is not None else _monthly_factors(sat, obs, ids, min_mm, fmin, fmax)
        else:
            fac = _monthly_factors(sat, obs, ids, min_mm, fmin, fmax)
            if method == "annual":
                fac = fac.mean(axis=1, keepdims=True) * np.ones((1, 12))
        errs = []
        for hi, hid in enumerate(ids):
            if hid not in obs.columns: continue
            keep = [j for j in range(len(ids)) if j != hi]
            o = obs[hid].reindex(sat.index).values; s = sat[hid].values
            for m in range(1, 13):
                F = float(np.clip(_idw(gx[keep], gy[keep], fac[keep, m - 1],
                          np.array([[gx[hi]]]), np.array([[gy[hi]]]), idw_power)[0, 0], fmin, fmax))
                sel = (sat.index.month == m) & np.isfinite(o) & (s > 0) & (o >= min_mm)
                for k in np.where(sel)[0]:
                    errs.append(s[k] * F - o[k])
        errs = np.array(errs)
        return {"rmse": float(np.sqrt(np.mean(errs**2))) if errs.size else float("nan"),
                "bias": float(errs.mean()) if errs.size else float("nan"), "n": int(errs.size)}

    # legacy elevation LOO
    z = stations.set_index("id")["elev"]; errs = []
    for t in obs.index:
        r = {sid: obs.loc[t, sid] / sat.loc[t, sid] for sid in ids
             if sid in obs.columns and np.isfinite(obs.loc[t, sid]) and sat.loc[t, sid] > 0}
        if len(r) < 3: continue
        for held in list(r):
            if not np.isfinite(z.get(held, np.nan)): continue
            others = [k for k in r if k != held and np.isfinite(z.get(k, np.nan))]
            if len(others) < 2: continue
            zz = np.array([z[k] for k in others], float); rr = np.array([r[k] for k in others], float)
            try: slope, inter = np.polyfit(zz, rr, 1) if np.ptp(zz) > 0 else (0.0, rr.mean())
            except (np.linalg.LinAlgError, ValueError): slope, inter = 0.0, float(rr.mean())
            fac1 = float(np.clip(inter + slope * z[held], fmin, fmax))
            errs.append(sat.loc[t, held] * fac1 - obs.loc[t, held])
    errs = np.array(errs)
    if errs.size == 0: return {"rmse": float("nan"), "bias": float("nan"), "n": 0}
    return {"rmse": float(np.sqrt(np.mean(errs**2))), "bias": float(np.mean(errs)), "n": int(len(errs))}


# ============================ Lab 3 helpers ============================
# WA+ land-use classes (Nepal-oriented starter). code -> (category, name)
WAPLUS_CLASSES = {
    1: ("Protected", "Glacier & snow"),
    2: ("Protected", "Protected forest / wetland"),
    3: ("Utilized",  "Forest"),
    4: ("Utilized",  "Shrub / grassland"),
    5: ("Utilized",  "Bare / rock"),
    6: ("Modified",  "Rainfed cropland"),
    7: ("Modified",  "Settlement / urban"),
    8: ("Managed",   "Irrigated cropland"),
    9: ("Managed",   "Water body / reservoir"),
}

# ESA WorldCover code -> WA+ code (irrigated split needs the command-area overlay; see notebook)
WORLDCOVER_TO_WAPLUS = {
    10: 3,   # tree cover        -> Forest (Utilized)
    20: 4,   # shrubland         -> Shrub/grass
    30: 4,   # grassland         -> Shrub/grass
    40: 6,   # cropland          -> Rainfed (default; overlay reclasses to 8 Irrigated)
    50: 7,   # built-up          -> Settlement (Modified)
    60: 5,   # bare / sparse     -> Bare/rock (Utilized)
    70: 1,   # snow & ice        -> Glacier & snow (Protected)
    80: 9,   # permanent water   -> Water body (Managed)
    90: 2,   # herbaceous wetland -> Protected wetland
    95: 2,   # mangroves         -> Protected wetland
    100: 4,  # moss & lichen     -> Shrub/grass
}


def accuracy_report(y_true, y_pred, labels=None):
    """Confusion matrix + overall / kappa / per-class producer's & user's accuracy."""
    from sklearn.metrics import confusion_matrix, cohen_kappa_score, accuracy_score
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    labels = labels if labels is not None else sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    cm = confusion_matrix(y_true, y_pred, labels=labels).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        pa = np.divide(np.diag(cm), cm.sum(axis=1))   # producer's = recall
        ua = np.divide(np.diag(cm), cm.sum(axis=0))   # user's = precision
    return {"labels": list(labels), "confusion": cm.astype(int),
            "overall": float(accuracy_score(y_true, y_pred)),
            "kappa": float(cohen_kappa_score(y_true, y_pred)),
            "producers": {int(l): round(float(p), 3) for l, p in zip(labels, np.nan_to_num(pa))},
            "users":     {int(l): round(float(u), 3) for l, u in zip(labels, np.nan_to_num(ua))}}


def remap_landuse(lc, mapping):
    """Remap a land-cover map (DataArray or ndarray) to WA+ codes via a {cover:wa} dict."""
    arr = np.asarray(lc)
    out = np.zeros(arr.shape, dtype="int16")
    for k, v in mapping.items():
        out[arr == k] = v
    if hasattr(lc, "dims"):            # xarray DataArray
        r = lc.copy(data=out); r.name = "lu"; return r
    return out


def apply_command_area(lu, command_mask, irrigated_code=8, crop_code=6):
    """Where the irrigation command-area mask is 1 AND lu is rainfed crop, set Irrigated (Managed)."""
    arr = np.asarray(lu).copy(); cm = np.asarray(command_mask)
    arr[(arr == crop_code) & (cm == 1)] = irrigated_code
    if hasattr(lu, "dims"):            # xarray DataArray
        r = lu.copy(data=arr.astype("int16")); r.name = "lu"; return r
    return arr


def check_same_grid(nc_files, gridspec):
    """Return [(file,(h,w))] for any NetCDF not on the canonical grid; empty list = all aligned."""
    import xarray as xr
    bad = []
    for f in nc_files:
        ds = xr.open_dataset(f)
        grid_vars = [v for v in ds.data_vars if ds[v].ndim >= 2]        # skip scalar 'spatial_ref' (rioxarray CRS holder)
        da = ds[grid_vars[0] if grid_vars else list(ds.data_vars)[0]]
        h = da.sizes.get("y") or da.sizes.get("lat")
        w = da.sizes.get("x") or da.sizes.get("lon")
        if (h, w) != (gridspec["height"], gridspec["width"]):
            bad.append((f, (h, w)))
    return bad


def assemble_cube(cube_paths, lu_nc=None, basin_config="basin_config.json"):
    """Write the data-cube + land-use paths into basin_config.json (freezes the ARD wiring)."""
    bc = json.load(open(basin_config))
    for k, v in cube_paths.items():
        bc["data_cube"]["monthly"][k] = v
    if lu_nc:
        bc["gis_data"]["lu"] = lu_nc
    json.dump(bc, open(basin_config, "w"), indent=2)
    return bc


# ============================ Lab 4 helpers (hydroloop) ============================
# Root depth per WA+ land-use class (metres) — edit for Nepal soils.
ROOT_DEPTH_M = {1: 0.05, 2: 1.0, 3: 1.2, 4: 0.5, 5: 0.10, 6: 0.6, 7: 0.2, 8: 0.8, 9: 0.05}


def interception_from_lai(LAI, P, NRD=None, k=0.2):
    """Monthly canopy interception (mm) from LAI.

    Per rain day (von Hoyningen-Huene / Braden form, as in WA+ hydroloop):
        cap = k·LAI  (mm per rain day) ;  P_day = P / NRD
        I_day = cap·(1 − 1/(1 + P_day/cap)) ;  I = I_day·NRD   (bounded 0..P)
    Pass NRD (rain days per month). Without NRD the per-day capacity is applied to the monthly
    total (legacy behaviour) — that badly under-estimates interception; avoid it.
    """
    cap = k * LAI
    capw = cap.where(cap > 0, 1e-6)
    if NRD is not None:
        nrd = NRD.where(NRD >= 1, 1.0)
        pday = P / nrd
        I = cap * (1 - 1 / (1 + pday / capw)) * nrd
    else:
        I = cap * (1 - 1 / (1 + P / capw))
    I = I.where(cap > 0, 0.0)
    return I.where(I <= P, P).clip(min=0)


def smmax_from_lu(lu, root_depth=None, awc=0.12):
    """Max root-zone soil moisture (mm) per pixel = root_depth(m)·1000·AWC.

    root_depth: {WA+ class: metres} (defaults to ROOT_DEPTH_M) — spatial via land use.
    awc: available water content (m3/m3). Either a scalar (uniform, the classic 0.12) OR a
         per-pixel array/DataArray on the same grid as `lu` (e.g. field-capacity minus
         wilting-point from SoilGrids/OpenLandMap) — SMmax then varies with BOTH soil and land use.
    """
    rd = root_depth or ROOT_DEPTH_M
    arr = np.asarray(lu)
    rootm = np.zeros(arr.shape, "float32")               # rooting depth (m) per pixel, by class
    for k, v in rd.items():
        rootm[arr == k] = v
    awc_arr = np.asarray(awc, "float32")                 # scalar broadcasts; array is used per-pixel
    out = (rootm * 1000.0 * awc_arr).astype("float32")
    if hasattr(lu, "dims"):
        return lu.copy(data=out).astype("float32").rename("smmax")
    return out


def run_sm_balance(P, ET, I, NRD, SMmax, cf=1.0, sm_init_frac=0.5, et_includes_interception=True):
    """
    Pixel monthly soil-moisture balance (WA_jordan model_SMBalance logic).

    et_includes_interception=True (default; MOD16 and WaPOR AETI both include wet-canopy evaporation):
      Ei = min(I, ET)  — interception that evaporates is part of the satellite ET and is GREEN water
      Pe = P − Ei ; ET_soil = ET − Ei   (the soil only supplies what the canopy did not)
    et_includes_interception=False: legacy (Pe = P − I, soil supplies all of ET — counts I twice).

      SRO = SCS-CN(Pe, NRD, SMmax, SM, cf) ; infil = Pe − SRO ; green = SM + infil
      ET_green_soil = min(ET_soil, green) ; ET_blue (etincr) = ET_soil − ET_green_soil
      etrain = Ei + ET_green_soil  (so etrain + etincr = ET exactly)
      PERC = max(green − ET_green_soil − SMmax, 0) ; SM carried to next month
    Closure per pixel: P − etrain − SRO − PERC = ΔSM   (blue ET is supplied from outside the bucket).
    Returns dict of DataArrays: etrain, etincr, sro, perc, sm.
    """
    T = P.sizes["time"]
    smmax = np.asarray(SMmax, "float32")
    SM = smmax * sm_init_frac
    out = {k: np.zeros((T,) + smmax.shape, "float32") for k in ["etrain", "etincr", "sro", "perc", "sm"]}
    for t in range(T):
        Pt = np.nan_to_num(np.asarray(P.isel(time=t)))
        Et = np.nan_to_num(np.asarray(ET.isel(time=t)))
        It = np.nan_to_num(np.asarray(I.isel(time=t)))
        nrd = np.maximum(np.nan_to_num(np.asarray(NRD.isel(time=t))), 1.0)
        if et_includes_interception:
            Ei = np.minimum(np.minimum(It, Et), Pt)
            Pe = np.maximum(Pt - Ei, 0.0)
            Es = np.maximum(Et - Ei, 0.0)
        else:
            Ei = np.zeros_like(Pt)
            Pe = np.maximum(Pt - It, 0.0)
            Es = Et
        x = Pe / nrd
        sro = np.where(Pe > 0, (x ** 2) / (x + cf * np.maximum(smmax - SM, 1e-6)) * nrd, 0.0)
        sro = np.minimum(sro, Pe)
        infil = Pe - sro
        green = SM + infil
        etg = np.minimum(Es, green)
        etb = np.maximum(Es - etg, 0.0)
        after = green - etg
        perc = np.maximum(after - smmax, 0.0)
        SM = np.clip(after - perc, 0.0, smmax)
        out["etrain"][t], out["etincr"][t], out["sro"][t], out["perc"][t], out["sm"][t] = Ei + etg, etb, sro, perc, SM
    coords = {"time": P["time"], P.dims[-2]: P[P.dims[-2]], P.dims[-1]: P[P.dims[-1]]}
    dims = ("time", P.dims[-2], P.dims[-1])
    return {k: xr.DataArray(v, dims=dims, coords=coords, name=k) for k, v in out.items()}


def sm_closure(P, r, SMmax, sm_init_frac, mask):
    """Basin-mean closure residual (mm/month) of a run_sm_balance result:
    P − etrain − SRO − PERC − ΔSM, averaged over the period. Should be ~0 (P = the liquid input used)."""
    m = (mask == 1)
    ydim, xdim = P.dims[-2], P.dims[-1]
    sm0 = xr.DataArray(np.asarray(SMmax, "float32") * sm_init_frac, dims=(ydim, xdim),
                       coords={ydim: P[ydim], xdim: P[xdim]})
    dsm = (r["sm"].isel(time=-1) - sm0)
    flux = (P.fillna(0) - r["etrain"] - r["sro"] - r["perc"]).sum("time")
    res = (flux - dsm).where(m)
    return float(res.mean()) / P.sizes["time"]


def temperature_cube(elev, sealevel_monthly_c, dates, lapse=-0.0065):
    """
    Build a monthly air-temperature cube (°C) from an elevation grid and a 12-value
    sea-level monthly cycle, using a lapse rate: T(t,y,x) = T0[month] + lapse·elevation.
    `elev` is a 2-D DataArray on the WA+ grid; `sealevel_monthly_c` is length-12 (Jan..Dec).
    Offline / screening fallback — temperature_from_era5 uses real monthly ERA5-Land values instead.
    """
    e = np.asarray(elev, float)
    months = [pd.Timestamp(t).month for t in dates]
    data = np.stack([sealevel_monthly_c[m - 1] + lapse * e for m in months]).astype("float32")
    ydim, xdim = elev.dims[-2], elev.dims[-1]
    return xr.DataArray(data, dims=("time", ydim, xdim),
                        coords={"time": pd.to_datetime(dates), ydim: elev[ydim], xdim: elev[xdim]},
                        name="T")


def fit_lapse_rate(t_coarse, z_coarse, default=-0.0065, bounds=(-0.0100, -0.0020), min_cells=6, min_r2=0.5):
    """Monthly lapse rate (°C per m) from coarse reanalysis cells: regress each month's cell temperature on the
    cell elevation. t_coarse: (time, y, x) array; z_coarse: (y, x). A month with too few cells, a weak fit
    (r² < min_r2) or a slope outside `bounds` falls back to `default`. Returns (slopes, r2) arrays per time."""
    t = np.asarray(t_coarse, float); z = np.asarray(z_coarse, float)
    slopes, r2s = [], []
    for k in range(t.shape[0]):
        ok = np.isfinite(t[k]) & np.isfinite(z)
        if ok.sum() < min_cells or np.ptp(z[ok]) < 200:
            slopes.append(default); r2s.append(np.nan); continue
        b, a = np.polyfit(z[ok], t[k][ok], 1)
        pred = a + b * z[ok]; ss = ((t[k][ok] - t[k][ok].mean()) ** 2).sum()
        r2 = 1 - ((t[k][ok] - pred) ** 2).sum() / ss if ss > 0 else np.nan
        good = np.isfinite(r2) and r2 >= min_r2 and bounds[0] <= b <= bounds[1]
        slopes.append(float(b) if good else default); r2s.append(float(r2) if np.isfinite(r2) else np.nan)
    return np.array(slopes), np.array(r2s)


def temperature_from_era5(t_tif, zcell_tif, elev, gridspec, dates, lapse=-0.0065, fit_lapse=False):
    """Monthly 2 m air temperature (°C) on the WA+ grid from coarse reanalysis (ERA5-Land monthly), downscaled
    by elevation:  T(pixel, m) = T_cell(m) + Γ_m · (z_pixel − z_cell).

    t_tif     : multiband GeoTIFF, one band per month, in °C (e.g. ERA5-Land temperature_2m − 273.15)
    zcell_tif : the DEM averaged over each reanalysis cell, on the same grid as t_tif
    elev      : 2-D DataArray of pixel elevation on the WA+ grid (the model grid)
    lapse     : Γ in °C per m (default −0.0065) — used for every month, or as the fallback when fit_lapse=True
    fit_lapse : fit Γ per month from the coarse cells (fit_lapse_rate); Nepal's monsoon and winter lapse rates differ
    Returns (T DataArray (time, y, x) on elev's coordinates, info dict with the monthly lapse rates).
    """
    dates = pd.to_datetime(list(dates))
    tc = rioxarray.open_rasterio(t_tif, masked=True)
    zc = rioxarray.open_rasterio(zcell_tif, masked=True).squeeze("band", drop=True)
    n = min(int(tc.sizes["band"]), len(dates))
    if n < len(dates):
        raise ValueError(f"{t_tif} has {tc.sizes['band']} months but the model has {len(dates)} — check the period")
    tc = tc.isel(band=slice(0, n))
    if fit_lapse:
        g, r2 = fit_lapse_rate(tc.values, zc.values, default=lapse)
    else:
        g, r2 = np.full(n, float(lapse)), np.full(n, np.nan)
    yd, xd = elev.dims[-2], elev.dims[-1]
    def _on(da):
        out = regrid(da, gridspec, "bilinear").fillna(regrid(da, gridspec, "nearest"))   # bilinear, nearest at the edges
        out = out.rename({out.dims[-2]: yd, out.dims[-1]: xd})
        if out.shape[-2:] == elev.shape:
            return out.assign_coords({yd: elev[yd].values, xd: elev[xd].values})
        return out.interp({yd: elev[yd], xd: elev[xd]}, method="nearest")
    tg = _on(tc)                                              # (band, y, x)
    zg = _on(zc.expand_dims(band=[1])).isel(band=0, drop=True)
    e = np.asarray(elev, float)
    data = np.asarray(tg.values, float) + g[:, None, None] * (e - np.asarray(zg.values, float))[None]
    T = xr.DataArray(data.astype("float32"), dims=("time", yd, xd),
                     coords={"time": dates[:n], yd: elev[yd], xd: elev[xd]}, name="T")
    T.attrs.update({"units": "degC", "source": "ERA5-Land downscaled by elevation"})
    info = {"source": "ERA5-Land monthly 2 m temperature, downscaled by elevation",
            "lapse_C_per_km": [round(1000 * float(v), 2) for v in g],
            "lapse_r2": [None if not np.isfinite(v) else round(float(v), 2) for v in r2],
            "fit_lapse": bool(fit_lapse)}
    return T, info


def snow_module(P, T, ddf=4.0, t_snow=1.0, t_melt=0.0, trans=1.5, swe_init=0.0,
                glacier=None, ddf_ice=7.0):
    """
    Temperature-index (degree-day) snow + glacier model, monthly. Redistributes
    precipitation in TIME (winter snow → spring/summer melt), and — where a glacier mask
    is given — melts exposed ICE once the seasonal snowpack is gone. Glacier melt is net
    mass loss (a negative ΔS): stored ice released as streamflow, the term that props up
    dry-season flow in a glaciated Himalayan basin.

      rain_frac  = clip((T − (t_snow − trans)) / (2·trans), 0, 1)     # linear snow↔rain split
      snowfall   = P·(1 − rain_frac) ;  rain = P·rain_frac
      PDD        = days_in_month · max(T − t_melt, 0)                 # positive degree-days
      snow_melt  = min(SWE + snowfall, ddf · PDD)                     # snow first, capped at pack
      SWE       += snowfall − snow_melt   (carried to next month)
      ice_melt   = ddf_ice · (PDD − snow_melt/ddf)  where glacier AND SWE exhausted   (else 0)
      liquid     = rain + snow_melt + ice_melt                        # what reaches the soil

    ddf ~3–5 (seasonal snow), ddf_ice ~6–9 (bare ice, darker → melts faster). glacier: a 2-D
    bool/0-1 mask of permanent-ice pixels (e.g. lu==glacier class, or elevation > snowline).
    Returns DataArrays: snowfall, rain, snow_melt, ice_melt, melt (snow+ice), swe, liquid.
    """
    T_ = P.sizes["time"]
    shape = np.asarray(P.isel(time=0)).shape
    days = np.array([pd.Timestamp(t).days_in_month for t in P["time"].values], float)
    gl = None if glacier is None else (np.asarray(glacier) > 0)
    keys = ["snowfall", "rain", "snow_melt", "ice_melt", "melt", "swe", "liquid"]
    out = {k: np.zeros((T_,) + shape, "float32") for k in keys}
    SWE = np.full(shape, float(swe_init), "float32")
    for t in range(T_):
        Pt = np.nan_to_num(np.asarray(P.isel(time=t), float))
        Tt = np.nan_to_num(np.asarray(T.isel(time=t), float))
        rain_frac = np.clip((Tt - (t_snow - trans)) / (2.0 * trans), 0.0, 1.0)
        snowfall = Pt * (1.0 - rain_frac)
        rain = Pt * rain_frac
        pdd = days[t] * np.maximum(Tt - t_melt, 0.0)
        avail = SWE + snowfall
        snow_melt = np.minimum(avail, ddf * pdd)
        SWE = np.maximum(avail - snow_melt, 0.0)
        ice_melt = np.zeros(shape, "float32")
        if gl is not None:
            rem_pdd = np.maximum(pdd - snow_melt / ddf, 0.0)          # degree-days left after snow
            ice_melt = np.where(gl & (SWE <= 1e-6), ddf_ice * rem_pdd, 0.0)
        melt = snow_melt + ice_melt
        out["snowfall"][t], out["rain"][t] = snowfall, rain
        out["snow_melt"][t], out["ice_melt"][t], out["melt"][t] = snow_melt, ice_melt, melt
        out["swe"][t], out["liquid"][t] = SWE, rain + melt
    coords = {"time": P["time"], P.dims[-2]: P[P.dims[-2]], P.dims[-1]: P[P.dims[-1]]}
    dims = ("time", P.dims[-2], P.dims[-1])
    return {k: xr.DataArray(v, dims=dims, coords=coords, name=k) for k, v in out.items()}


def estimate_nrd(P, mm_per_wetday=10.0):
    """Estimate monthly number of rain days from monthly P (fallback when no daily data).
    NRD ≈ P / mm_per_wetday, clipped to [1, days_in_month]. Prefer real CHIRPS-daily counts."""
    nrd = (P / mm_per_wetday).clip(min=1)
    days = xr.DataArray([pd.Timestamp(t).days_in_month for t in P["time"].values],
                        dims=["time"], coords={"time": P["time"]})
    nrd = nrd.where(nrd <= days, days)
    nrd.name = "NRD"
    return nrd


# ============================ Lab 5 helpers (WA+ sheets) ============================
# Per WA+ class: managed(True)/natural(False) and beneficial fraction of ET. Edit for Nepal.
LU_FRACTIONS = {
    1: {"managed": False, "beneficial": 0.00},  # glacier/snow
    2: {"managed": False, "beneficial": 0.85},  # protected forest/wetland
    3: {"managed": False, "beneficial": 0.90},  # forest
    4: {"managed": False, "beneficial": 0.50},  # shrub/grass
    5: {"managed": False, "beneficial": 0.00},  # bare/rock
    6: {"managed": True,  "beneficial": 0.80},  # rainfed crop
    7: {"managed": True,  "beneficial": 0.20},  # settlement/urban
    8: {"managed": True,  "beneficial": 0.85},  # irrigated crop
    9: {"managed": True,  "beneficial": 0.00},  # water body (open-water evap)
}


def _annual_mean_vol(da, m, res):
    """Basin volume (MCM), annual mean, of a monthly depth cube (mm) over mask m."""
    factor = res * res * 1e-9                       # mm·pixel -> MCM
    ydim, xdim = da.dims[-2], da.dims[-1]
    s = (da.where(m).sum(dim=[ydim, xdim]) * factor).to_pandas()
    return float(s.groupby(s.index.year).sum().mean())


def sheet_volumes(cubes, mask, res):
    """Annual-mean basin volumes (MCM) for each flux cube in `cubes`."""
    m = (mask == 1)
    return {k: _annual_mean_vol(v, m, res) for k, v in cubes.items()}


def sheet1_resource_base(V, q_obs=None, net_blue=True, inflow_sw=0.0, transfers_in=0.0, transfers_out=0.0):
    """Sheet 1 (MCM/yr): inflows, ET depletion, modelled outflow and the closure term.

    Water balance of the domain (basin or irrigation scheme), all MCM/yr:
        P + inflow_sw + transfers_in  =  ET + outflow + transfers_out + dS
    inflow_sw     : surface water entering across the boundary (an upstream river; 0 for a closed watershed).
    transfers_in  : water imported by canal/tunnel/pipe — inter-basin transfer, or the canal headworks
                    diversion that feeds an irrigation scheme (measured, e.g. from discharge records).
    transfers_out : water exported by canal/tunnel/pipe — e.g. a hydropower tunnel that releases into
                    another basin, or a diversion to a neighbouring scheme.
    Modelled outflow = SRO + PERC + inflow_sw + transfers_in − transfers_out − blue ET (net_blue=True:
    blue water is consumed from the water available in the domain, imports included).
    storage_change_dS = gross inflow − ET − outflow − transfers_out = soil-moisture change (+ model imbalance);
    measured transfers cancel out of it, so they never hide a closure problem.
    net_inflow = gross inflow − dS  (= ET + outflow + transfers_out).
    q_obs: optional observed annual outflow (MCM/yr, e.g. the outlet gauge or the scheme's drains).
    Older keys are kept: gross_inflow_P is rainfall only; gross_inflow adds the surface/transfer terms.
    """
    qin, tin, tout = float(inflow_sw or 0.0), float(transfers_in or 0.0), float(transfers_out or 0.0)
    outflow = (V.get("sro", 0.0) + V.get("perc", 0.0) + qin + tin - tout
               - (V.get("etincr", 0.0) if net_blue else 0.0))
    gross = V["P"] + qin + tin
    dS = gross - V["ET"] - outflow - tout
    out = {"gross_inflow_P": V["P"], "inflow_surface": qin, "transfers_in": tin, "transfers_out": tout,
           "gross_inflow": gross, "ET_depleted": V["ET"], "outflow_est": outflow,
           "storage_change_dS": dS, "closure_term": dS, "net_inflow": gross - dS,
           "ET_green": V.get("etrain"), "ET_blue": V.get("etincr")}
    if q_obs is not None:
        out["outflow_observed"] = float(q_obs)
        out["outflow_bias_pct"] = 100.0 * (outflow - q_obs) / q_obs if q_obs else float("nan")
    return out


def sheet2_et(ET, lu, mask, res, fractions=LU_FRACTIONS, T=None):
    """Sheet 2 (MCM): ET by class, beneficial/non-beneficial and managed/natural partitions.

    Beneficial ET:
      - default (T is None): beneficial = ET x per-class beneficial fraction (LU assumption).
      - physical (T given, a monthly transpiration cube on the same grid, e.g. WaPOR v3 L1-T-D):
        beneficial = transpiration (the productive consumption); non-beneficial = ET - T
        (soil/open-water evaporation + interception). Use T from the SAME product family as ET
        (ET_SOURCE='wapor') so T <= ET holds; per-class beneficial is clipped to [0, class ET].
    """
    m = (mask == 1); byc = {}; ben_byc = {}; ben = man = nat = tot = 0.0
    for cls, fr in fractions.items():
        mc = m & (lu == cls)
        v = _annual_mean_vol(ET, mc, res)
        byc[cls] = v; tot += v
        if T is not None:
            b = min(_annual_mean_vol(T, mc, res), v)      # beneficial = transpiration, capped at class ET
        else:
            b = v * fr["beneficial"]
        ben_byc[cls] = b; ben += b
        man += v if fr["managed"] else 0.0
        nat += 0.0 if fr["managed"] else v
    return {"by_class": byc, "beneficial_by_class": ben_byc, "total": tot, "beneficial": ben,
            "non_beneficial": tot - ben, "managed": man, "natural": nat,
            "beneficial_source": "WaPOR transpiration (physical)" if T is not None else "LU fractions"}


def sheet3_productivity(ndm, ET, lu, mask, res, price=None, classes=(6, 8), units="kg C"):
    """Sheet 3: biomass, consumed water and water productivity over AGRICULTURAL land (default WA+
    classes 6 rainfed + 8 irrigated cropland; classes=None = whole basin).

    ndm is a per-area flux (e.g. MOD17 GPP in kg C m-2 per month), so mass = sum(ndm x pixel area).
    WP_physical = biomass / ET volume  ->  `units` per m3 of ET.  WP_economic = WP_physical x price
    (price per unit of `units`).
    """
    m = (mask == 1)
    if classes is not None:
        m = m & lu.isin(list(classes))
    ydim, xdim = ndm.dims[-2], ndm.dims[-1]
    area = float(res) * float(res)                                   # m2 per pixel
    et_m3 = _annual_mean_vol(ET, m, res) * 1e6
    bio = (ndm.where(m).sum(dim=[ydim, xdim]) * area).to_pandas()   # mass per month
    bio_annual = float(bio.groupby(bio.index.year).sum().mean())
    out = {"biomass_annual": bio_annual, "ET_m3": et_m3,
           "WP_physical": (bio_annual / et_m3) if et_m3 else float("nan"),
           "classes": list(classes) if classes is not None else "all",
           "area_km2": float(m.sum()) * area / 1e6, "units": f"{units} per m3 of ET"}
    if price is not None:
        out["WP_economic"] = out["WP_physical"] * price
    return out


def sheet4_withdrawals(etincr, sro, perc, lu, mask, res, fractions=LU_FRACTIONS,
                       irrigated=(8,), efficiency=0.5, withdrawal_obs=None):
    """Sheet 4 (MCM/yr): irrigation withdrawals inferred from consumed blue water.

    consumed_blue_ET = incremental (blue) ET on irrigated land (default WA+ class 8).
    withdrawal_est   = consumed / efficiency   (efficiency = consumed fraction of what is diverted;
                       ~0.4-0.6 for surface irrigation — an ASSUMPTION to state in the log).
    recoverable_return = withdrawal - consumed  (return flow from irrigation, reusable downstream).
    Rain-driven runoff from rainfed fields or settlements is NOT a withdrawal and is excluded.
    Also reports where the basin's blue ET occurs, so Sheet 1's blue ET can be reconciled.
    withdrawal_obs: MEASURED annual withdrawal (MCM/yr, e.g. canal headworks + metered pumping). When given,
                    it replaces the estimate and the efficiency becomes an OUTPUT (consumed ÷ withdrawn).
    """
    m = (mask == 1)
    irr = m & lu.isin(list(irrigated))
    managed = [c for c, f in fractions.items() if f["managed"]]
    consumed = _annual_mean_vol(etincr, irr, res)
    if withdrawal_obs is not None:
        withdrawal = float(withdrawal_obs)
        efficiency = consumed / withdrawal if withdrawal else float("nan")
    else:
        withdrawal = consumed / efficiency if efficiency else float("nan")
    return {"consumed_blue_ET": consumed, "withdrawal_est": withdrawal,
            "withdrawal_source": "measured" if withdrawal_obs is not None else "estimated (consumed / efficiency)",
            "recoverable_return": withdrawal - consumed, "efficiency": efficiency,
            "irrigated_classes": list(irrigated),
            "blue_ET_irrigated": consumed,
            "blue_ET_other_managed": _annual_mean_vol(etincr, m & lu.isin(managed) & ~lu.isin(list(irrigated)), res),
            "blue_ET_natural": _annual_mean_vol(etincr, m & ~lu.isin(managed), res),
            "runoff_from_irrigated": _annual_mean_vol(sro, irr, res) + _annual_mean_vol(perc, irr, res)}


def sheet_consistency(s1, s2):
    """Cross-sheet identities (MCM/yr) — residuals should be ~0. A non-zero 'S2 total ET − S1 ET' usually
    means land-use cells with no WA+ class (NaN / unmapped codes) inside the basin."""
    out = {"S2 total ET − S1 ET": s2["total"] - s1["ET_depleted"],
           "S2 beneficial+nonben − total": (s2["beneficial"] + s2["non_beneficial"]) - s2["total"],
           "S2 managed+natural − total": (s2["managed"] + s2["natural"]) - s2["total"],
           "S2 sum of classes − total": sum(s2["by_class"].values()) - s2["total"]}
    return out


def sheet_diagnostics(s1, s2=None, s4=None, open_water_E=None, tol_dS=5.0, tol_q=15.0):
    """Plausibility checks that CAN fail (unlike the identities). Returns rows (check, value, limit, ok)."""
    rows = []
    P = s1.get("gross_inflow", s1["gross_inflow_P"])
    rows.append(("|closure term| / gross inflow (%)", 100 * abs(s1["storage_change_dS"]) / P if P else float("nan"), tol_dS))
    if s1.get("ET_green") is not None and s1.get("ET_blue") is not None and s1["ET_depleted"]:
        rows.append(("model green+blue ET vs satellite ET (%)",
                     100 * abs(s1["ET_green"] + s1["ET_blue"] - s1["ET_depleted"]) / s1["ET_depleted"], 1.0))
    if "outflow_observed" in s1:
        rows.append(("modelled vs observed outflow (%)", abs(s1["outflow_bias_pct"]), tol_q))
    if s4 is not None and s1.get("ET_blue"):
        rows.append(("S4 consumed > S1 blue ET (MCM)", max(0.0, s4["consumed_blue_ET"] - s1["ET_blue"]), 0.5))
        rows.append(("blue ET on natural land (% of blue ET)", 100 * s4["blue_ET_natural"] / s1["ET_blue"], 25.0))
    if s2 is not None and open_water_E is not None:
        wb = s2["by_class"].get(9, 0.0)
        rows.append(("water-body ET vs JRC open water (%)", 100 * abs(wb - open_water_E) / max(open_water_E, 1e-6), 50.0))
    return [{"check": c, "value": round(float(v), 2), "limit": l, "ok": bool(v <= l)} for c, v, l in rows]


# ============================ Lab 6 helpers (synthesis) ============================
def to_mcm(da, mask, res):
    """Monthly basin volume (MCM) series from a monthly depth cube (mm)."""
    return basin_series(da, mask, how="sum") * (res * res * 1e-9)


def outflow_series(sro, perc, mask, res, baseflow_frac=1.0, etincr=None):
    """Modelled basin outflow (MCM/month) = surface runoff + baseflow_frac·percolation
    (− blue ET, if etincr is given: blue water is drawn from the basin's rivers / groundwater).
    Same-month routing; months that would go negative are set to 0. Prefer route_outflow."""
    q = to_mcm(sro, mask, res) + baseflow_frac * to_mcm(perc, mask, res)
    if etincr is not None:
        q = (q - to_mcm(etincr, mask, res)).clip(lower=0)
    q.name = "Q_MCM"
    return q


def route_outflow(sro, perc, mask, res, alpha=0.0, k=1.0, etincr=None, inflow=None, diversion=None):
    """Basin outflow (MCM/month) with a linear groundwater store.

    fast  = (1 − alpha)·SRO                               (leaves in the same month)
    store inflow = alpha·SRO + PERC − blue ET             (blue ET is abstracted from the store;
                                                           the store cannot go below zero)
    slow  = S·(1 − e^(−1/k)) ;  Q = fast + slow           (k = recession constant, months)
    sro/perc/etincr may be (time,y,x) cubes in mm or monthly MCM pandas Series (faster for calibration).
    alpha=0 and etincr=None with a small k approaches same-month routing. Volume is conserved
    except for blue ET that the store cannot supply (reported as attribute 'unmet_blue_MCM').
    inflow    : monthly MCM Series ADDED at the outlet (upstream river or an inter-basin import above the gauge).
    diversion : monthly MCM Series TAKEN OUT above the gauge (hydropower tunnel to another basin, a canal off-take).
                It cannot exceed the flow; what could not be diverted is reported as 'undiverted_MCM'.
                For a run-of-river plant whose tailrace is ABOVE the gauge, do not pass it: the water returns.
    """
    _m = lambda x: x if isinstance(x, pd.Series) else to_mcm(x, mask, res)   # cubes or ready MCM series
    q_sro = _m(sro); q_perc = _m(perc)
    q_blue = _m(etincr) if etincr is not None else q_sro * 0.0
    c = 1.0 - np.exp(-1.0 / max(float(k), 1e-6))
    recharge = alpha * q_sro + q_perc
    S = max(float((recharge - q_blue).mean()) * k, 0.0)       # start near steady state
    slow, unmet = [], 0.0
    for v, b in zip(recharge.values, q_blue.values):
        S += v - b
        if S < 0: unmet += -S; S = 0.0
        q = S * c; S -= q; slow.append(q)
    Q = (1 - alpha) * q_sro + pd.Series(slow, index=q_sro.index)
    if inflow is not None:
        Q = Q + inflow.reindex(Q.index).fillna(0.0)
    undiv = 0.0
    if diversion is not None:
        d = diversion.reindex(Q.index).fillna(0.0)
        took = np.minimum(d, Q.clip(lower=0)); undiv = float((d - took).sum())
        Q = Q - took
    Q.name = "Q_MCM"; Q.attrs["unmet_blue_MCM"] = unmet; Q.attrs["undiverted_MCM"] = undiv
    return Q


def env_flow(regime, standard="2001", frac2001=0.10, frac2026=0.30, eia=None):
    """Environmental flow regime (MCM/month) under a Nepal standard.
    2001: constant floor = frac·min(monthly-mean flow), or EIA figure if higher.
    2026: frac·(each month's mean flow), applied year-round."""
    if standard == "2001":
        val = frac2001 * float(regime.min())
        if eia is not None:
            val = max(val, eia)
        return pd.Series(val, index=regime.index)
    return frac2026 * regime


def utilisable_flow(q_month, standard, committed_annual=0.0,
                    frac2001=0.10, frac2026=0.30, eia=None):
    """Utilisable flow after environmental + committed flows. Returns regime + annual totals."""
    reg = q_month.groupby(q_month.index.month).mean()          # mean monthly regime (MCM/month)
    env = env_flow(reg, standard, frac2001, frac2026, eia)
    committed = committed_annual / 12.0
    util = (reg - env - committed).clip(lower=0)
    return {"regime": reg, "env": env, "utilisable": util,
            "annual_available": float(reg.sum()), "annual_env": float(env.sum()),
            "annual_committed": float(committed_annual), "annual_utilisable": float(util.sum())}


def scenario_available(q_base, P_series, ET_series, dP=0.0, dET=0.0):
    """First-order scenario availability (MCM/month): Q + dP·P − dET·ET (screening level).
    Kept for a quick look; prefer scenario_run() which actually re-runs the balance."""
    return (q_base + dP * P_series - dET * ET_series).clip(lower=0)


def convert_landuse(lu, from_code, to_code, fraction, seed=0):
    """
    Land-use scenario builder: convert a `fraction` (0..1) of pixels of `from_code`
    to `to_code`, at random. Use it to expand irrigation (rainfed 6 -> irrigated 8),
    afforest (shrub 4 -> forest 3), or degrade (forest 3 -> shrub 4). Returns a new map.
    """
    arr = np.asarray(lu).copy()
    idx = np.argwhere(arr == from_code)
    n = int(round(len(idx) * float(fraction)))
    if n > 0:
        rng = np.random.default_rng(seed)
        for j in rng.choice(len(idx), n, replace=False):
            arr[tuple(idx[j])] = to_code
    if hasattr(lu, "dims"):
        r = lu.copy(data=arr.astype("int16")); r.name = "lu"; return r
    return arr.astype("int16")


def scenario_run(P, ET, LAI, lu, mask, res, ndm=None, *, dP=0.0, dT=0.0, dET=0.0,
                 beta_t=0.03, lu_new=None, cf=1.0, standard="2001",
                 committed_annual=0.0, frac2001=0.10, frac2026=0.30, eia=None,
                 baseflow_frac=1.0, T=None, ddf=4.0, t_snow=1.0, t_melt=0.0,
                 glacier=None, ddf_ice=7.0, awc=0.12, sm_init=0.5, int_k=0.2,
                 alpha=None, k_rec=None, net_blue=False, et_includes_interception=True,
                 inflow=None, diversion=None):
    """
    Full scenario: perturb the drivers, RE-RUN the hydroloop and sheets, and return the
    new utilisable flow plus the sheet terms that move. Screening level, but internally
    consistent — every downstream number follows from the same perturbed inputs.

      Rainfall:      P'  = P·(1 + dP)                     (NRD and interception recomputed)
      Temperature:   ET' = ET·(1 + beta_t·dT + dET)       evaporative-demand change, ~3%/°C
      Land use:      lu' = lu_new (SMmax and the class partitions change)

    CAVEAT: ET here is scaled demand, not physically capped by supply; and the soil-bucket
    model does NOT resolve snow/glacier-melt timing — the single biggest gap for a warming
    Himalayan basin. Read a warming run as 'demand and irrigation requirement rise, outflow
    falls', and treat shifted-melt seasonality qualitatively.

    To reproduce Lab 4 exactly, pass its parameters (saved in hydroloop_params.json): awc (scalar or
    the SoilGrids field), cf, sm_init, int_k, and — if the groundwater store was calibrated — alpha,
    k_rec and net_blue=True. Without them the legacy defaults apply (AWC 0.12, same-month routing).
    inflow / diversion: monthly MCM Series of imports / exports at the outlet (Lab 4 transfers_monthly.csv
    'in_basin' / 'out_basin'). They are held at their baseline values in every scenario.
    """
    P2 = P * (1.0 + dP)
    ET2 = (ET * (1.0 + beta_t * dT + dET)).clip(min=0)
    melt_vol = ice_vol = None
    if T is not None:                                  # snow-aware: warming shifts melt timing
        sn = snow_module(P2, T + dT, ddf=ddf, t_snow=t_snow, t_melt=t_melt,
                         glacier=glacier, ddf_ice=ddf_ice)
        Pin = sn["liquid"]                             # rain + snow-melt + ice-melt reaches the soil
        melt_vol = _annual_mean_vol(sn["melt"], (mask == 1), res)
        ice_vol = _annual_mean_vol(sn["ice_melt"], (mask == 1), res)
    else:
        Pin = P2
    NRD2 = estimate_nrd(Pin)
    I2 = interception_from_lai(LAI, Pin, NRD=NRD2, k=int_k)
    lu2 = lu_new if lu_new is not None else lu
    SMmax2 = smmax_from_lu(lu2, awc=awc)
    fx = run_sm_balance(Pin, ET2, I2, NRD2, np.asarray(SMmax2), cf=cf, sm_init_frac=sm_init,
                        et_includes_interception=et_includes_interception)
    if alpha is not None and k_rec is not None:
        Q2 = route_outflow(fx["sro"], fx["perc"], mask, res, alpha=alpha, k=k_rec,
                           etincr=fx["etincr"] if net_blue else None, inflow=inflow, diversion=diversion)
    else:
        Q2 = outflow_series(fx["sro"], fx["perc"], mask, res, baseflow_frac,
                            etincr=fx["etincr"] if net_blue else None)
        if inflow is not None:
            Q2 = Q2 + pd.Series(inflow).reindex(Q2.index).fillna(0.0)
        if diversion is not None:
            Q2 = (Q2 - pd.Series(diversion).reindex(Q2.index).fillna(0.0)).clip(lower=0)
    util = utilisable_flow(Q2, standard, committed_annual, frac2001, frac2026, eia)
    V = sheet_volumes({"P": P2, "ET": ET2, "etrain": fx["etrain"], "etincr": fx["etincr"],
                       "sro": fx["sro"], "perc": fx["perc"]}, mask, res)
    _yr = lambda q: float(pd.Series(q).groupby(pd.Series(q).index.year).sum().mean()) if q is not None else 0.0
    s1 = sheet1_resource_base(V, net_blue=net_blue, transfers_in=_yr(inflow), transfers_out=_yr(diversion))
    s2 = sheet2_et(ET2, lu2, mask, res)
    out = {"annual_utilisable": util["annual_utilisable"], "annual_available": util["annual_available"],
           "annual_env": util["annual_env"], "utilisable": util["utilisable"], "Q": Q2,
           "ET_total": s2["total"], "blue_ET": V.get("etincr"), "outflow": s1["outflow_est"],
           "beneficial": s2["beneficial"], "sheet1": s1, "sheet2": s2}
    if melt_vol is not None:
        out["melt"] = melt_vol
        out["glacier_melt"] = ice_vol
    if ndm is not None:
        out["sheet3"] = sheet3_productivity(ndm, ET2, lu2, mask, res)
    return out


# ============================ Optional: MIKE SHE ingest ============================
def to_wa_cube(da, gridspec, agg="sum", freq="MS", resampling="bilinear"):
    """Resample a (time,y,x) rio-georeferenced DataArray to monthly and onto the WA+ grid.
    agg='sum' for fluxes (ET, runoff, recharge), 'mean' for states (soil moisture, head)."""
    if "time" in da.dims:
        rs = da.resample(time=freq)
        da = rs.sum() if agg == "sum" else rs.mean()
    return regrid(da, gridspec, resampling=resampling)


def load_mike_she(var_map, gridspec, mike_crs, out_dir="."):
    """
    OPTIONAL — ingest MIKE SHE outputs into the WA+ cube. Needs `mikeio` (pip install mikeio;
    `mikeio1d` for river .res1d discharge). Default WA+ runs do NOT use this.

    var_map: {cube_key: {'path': <.dfs2>, 'item': <item name>, 'agg': 'sum'|'mean', 'nc': <file>}}
      e.g. {'et':{'path':'ET.dfs2','item':'ET','agg':'sum'},
            'sro':{'path':'OL.dfs2','item':'overland flow','agg':'sum'},
            'perc':{'path':'recharge.dfs2','item':'recharge','agg':'sum'},
            'i':{'path':'interception.dfs2','item':'interception','agg':'sum'}}
    Returns {cube_key: DataArray} on the WA+ grid and writes each to NetCDF.
    """
    import mikeio
    out = {}
    for key, spec in var_map.items():
        ds = mikeio.read(spec["path"], items=[spec["item"]])
        da = ds[spec["item"]].to_xarray()
        ren = {}
        for d in list(da.dims):
            dl = str(d).lower()
            if dl in ("y", "northing", "lat", "j"): ren[d] = "y"
            if dl in ("x", "easting", "lon", "i"): ren[d] = "x"
        da = da.rename(ren)
        da = da.rio.write_crs(mike_crs)
        cube = to_wa_cube(da, gridspec, agg=spec.get("agg", "sum"))
        cube.name = key
        cube.to_netcdf(os.path.join(out_dir, spec.get("nc", f"{key}.nc")))
        out[key] = cube
    return out


def discharge_to_mcm(q_m3s):
    """Convert an m3/s discharge time series (datetime-indexed) to monthly VOLUME in MCM."""
    idx = q_m3s.index
    dt = idx.to_series().diff().dt.total_seconds()
    dt.iloc[0] = dt.iloc[1] if len(dt) > 1 else 86400.0     # first step = second step
    vol = pd.Series(np.asarray(q_m3s.values, float) * dt.values, index=idx)
    m = vol.resample("MS").sum() / 1e6
    m.name = "Q_MCM"
    return m


def load_mike_river(res1d_path, column=None):
    """
    OPTIONAL — read MIKE Hydro / MIKE 11 river discharge (.res1d) and return a monthly
    discharge VOLUME series (MCM/month) for use as basin outflow in Lab 6. Needs `mikeio1d`.
    column: the discharge column to use; default = the last 'Discharge' column (usually the outlet).
    Discharge is assumed in m3/s.
    """
    from mikeio1d import Res1D
    df = Res1D(res1d_path).read()                 # DataFrame, datetime index, m3/s columns
    if column is None:
        cand = [c for c in df.columns if "Discharge" in str(c)]
        if not cand:
            raise ValueError("No 'Discharge' column found in the .res1d — pass column=<name>.")
        column = cand[-1]
    return discharge_to_mcm(df[column])


# ===================== Transfers, hydropower and irrigation schemes (command-area mode) =====================
def flow_series(src, dates=None, col=None, units="m3s"):
    """Monthly VOLUME series (MCM/month) for a canal, tunnel, drain or river.

    src   : a CSV path (index = date, values in `col` or the first numeric column), a pandas Series,
            or a number (a constant flow).
    units : 'm3s' = mean discharge in m3/s (daily or monthly records; converted with the real number of
            seconds in each month) | 'mcm' = already MCM per month.
    dates : the model's monthly index (month starts). The result is put on it; months without data are NaN
            (so gaps stay visible). A constant number needs `dates`.
    """
    if src is None or (isinstance(src, str) and not src):
        return None
    if isinstance(src, (int, float)):
        if dates is None:
            raise ValueError("a constant flow needs dates=")
        idx = pd.DatetimeIndex(dates)
        sec = idx.days_in_month.values * 86400.0
        v = np.full(len(idx), float(src)) * (sec / 1e6 if units == "m3s" else 1.0)
        return pd.Series(v, index=idx, name="Q_MCM")
    if isinstance(src, str):
        df = pd.read_csv(src, index_col=0, parse_dates=True)
        if col is None:
            col = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])][0]
        src = df[col]
    q = pd.Series(np.asarray(src.values, float), index=pd.DatetimeIndex(src.index)).sort_index()
    if units == "m3s":
        # mean discharge per month x seconds in that month (robust to daily or monthly records and to gaps)
        mq = q.resample("MS").mean()
        vol = mq * mq.index.days_in_month * 86400.0 / 1e6
    elif units == "mcm":
        vol = q.resample("MS").sum(min_count=1)
    else:
        raise ValueError("units must be 'm3s' or 'mcm'")
    vol.name = "Q_MCM"
    if dates is not None:
        vol = vol.reindex(pd.DatetimeIndex(dates))
    return vol


def hydropower_reach(q, q_design, e_flow=0.0, tailrace_in_domain=True):
    """Run-of-river hydropower on a monthly flow series (same units throughout: MCM/month or m3/s).

    diverted  = min(q_design, max(q − e_flow, 0))   — the plant takes what it can after leaving the e-flow
    reach     = q − diverted                          — what stays in the bypassed (depleted) reach
    returned  = diverted if the tailrace is inside the domain, else 0 (an inter-basin export)
    downstream= reach + returned                      — flow below the tailrace
    Returns a DataFrame. Hydropower consumes no water: with tailrace_in_domain=True the annual account is
    unchanged and only the bypassed reach is affected (check it against the e-flow in Lab 6).
    """
    q = pd.Series(q, dtype=float)
    qd = pd.Series(np.broadcast_to(np.asarray(q_design, float), q.shape), index=q.index)   # scalar or per month
    ef = pd.Series(np.broadcast_to(np.asarray(e_flow, float), q.shape), index=q.index)
    div = np.minimum(qd, (q - ef).clip(lower=0))
    reach = q - div
    ret = div if tailrace_in_domain else div * 0.0
    return pd.DataFrame({"flow": q, "diverted": div, "reach": reach, "returned": ret, "downstream": reach + ret,
                         "e_flow_met": reach >= ef - 1e-9})


def grid_from_vector(vector_path, wa_res=300, utm="EPSG:32644", buffer_m=1500.0, out="gridspec.json"):
    """Canonical WA+ grid around a polygon (command area, district, any non-watershed domain).
    The polygon bounds (in `utm`) plus `buffer_m` are snapped outward to multiples of wa_res."""
    import geopandas as gpd
    b = gpd.read_file(vector_path).to_crs(utm).total_bounds
    te = [b[0] - buffer_m, b[1] - buffer_m, b[2] + buffer_m, b[3] + buffer_m]
    return build_wa_grid(None, wa_res, utm, out=out, te=te)


def rasterize_vector(vector_path, gridspec, field=None, all_touched=False, res=None):
    """Burn polygons onto the WA+ grid (or onto a finer grid with the same extent: res=30).
    field=None -> 1 inside / 0 outside.  field='zone' -> integer codes 1..n in order of first appearance
    (returned with the code -> value mapping in da.attrs['codes'])."""
    import geopandas as gpd
    from rasterio.features import rasterize
    gdf = gpd.read_file(vector_path).to_crs(gridspec["crs"])
    gdf = gdf[gdf.geometry.notna()]
    r = float(res or gridspec["res"])
    xmin, ymin, xmax, ymax = gridspec["te"]
    w, h = int(round((xmax - xmin) / r)), int(round((ymax - ymin) / r))
    codes = {}
    if field is None:
        shapes = ((g, 1) for g in gdf.geometry)
    else:
        vals = list(dict.fromkeys(gdf[field].tolist()))
        codes = {i + 1: str(v) for i, v in enumerate(vals)}
        inv = {str(v): i + 1 for i, v in enumerate(vals)}
        shapes = ((g, inv[str(v)]) for g, v in zip(gdf.geometry, gdf[field]))
    arr = rasterize(shapes, out_shape=(h, w), transform=from_origin(xmin, ymax, r, r), fill=0,
                    dtype="int16", all_touched=all_touched)
    xs = xmin + (np.arange(w) + 0.5) * r
    ys = ymax - (np.arange(h) + 0.5) * r
    da = xr.DataArray(arr, dims=("y", "x"), coords={"y": ys, "x": xs})
    da.rio.write_crs(gridspec["crs"], inplace=True)
    da.attrs["codes"] = json.dumps(codes)
    return da


def mask_from_vector(vector_path, gridspec, nc="basin_mask.nc", tif="basin_mask_300m.tif",
                     tif30="basin_mask_30m.tif", all_touched=False):
    """Domain mask from a polygon (an irrigation command area instead of a delineated watershed).
    Writes the same files Lab 1 writes — basin_mask.nc / basin_mask_300m.tif on the WA+ grid and a 30 m
    copy (basin_mask_30m.tif, also usable as COMMAND_TIF in Lab 3) — so Labs 2–6 run unchanged."""
    m = rasterize_vector(vector_path, gridspec, all_touched=all_touched).astype("uint8")
    if int(m.sum()) == 0:          # polygon smaller than one cell: keep at least the touched cells
        m = rasterize_vector(vector_path, gridspec, all_touched=True).astype("uint8")
    m.name = "basin_mask"; m.attrs.pop("codes", None)
    if tif: m.rio.to_raster(tif)
    if nc: m.to_netcdf(nc)
    if tif30:
        m30 = rasterize_vector(vector_path, gridspec, res=30).astype("uint8"); m30.attrs.pop("codes", None)
        m30.rio.to_raster(tif30)
    return m


def distance_zones(mask, gridspec, lon, lat, n=3, labels=("Head", "Middle", "Tail")):
    """Split the domain into n equal-AREA zones by straight-line distance from the headworks (lon, lat).
    A first approximation of head / middle / tail reaches; when the canal layout is known, draw the reach
    polygons and use rasterize_vector(..., field=...) instead (distance along the canal is what matters)."""
    x0, y0 = Transformer.from_crs("EPSG:4326", gridspec["crs"], always_xy=True).transform(lon, lat)
    yd, xd = mask.dims[-2], mask.dims[-1]
    X, Y = np.meshgrid(mask[xd].values, mask[yd].values)
    d = np.hypot(X - x0, Y - y0)
    inside = np.asarray(mask) == 1
    qs = np.quantile(d[inside], np.linspace(0, 1, n + 1)[1:-1]) if inside.any() else []
    z = np.where(inside, np.digitize(d, qs) + 1, 0).astype("int16")
    da = xr.DataArray(z, dims=mask.dims[-2:], coords={yd: mask[yd], xd: mask[xd]}, name="zone")
    da.attrs["codes"] = json.dumps({i + 1: (labels[i] if i < len(labels) else f"Zone {i + 1}") for i in range(n)})
    da.attrs["distance_km_breaks"] = json.dumps([round(float(q) / 1000, 2) for q in qs])
    return da


def scheme_balance(P, ET, etrain, etincr, sro, perc, mask, res, q_canal, q_gw=None, q_drain=None, sm=None):
    """Monthly and annual water balance of an irrigation scheme (command area), in MCM.

    Inflows : rain P, canal supply q_canal (headworks), optional metered/estimated groundwater pumping q_gw.
    Outflows: ET (green = rain-fed, blue = fed by irrigation), drainage q_drain (if measured).
    Cubes are monthly mm (time, y, x) or ready monthly MCM Series; q_* are monthly MCM Series (flow_series).

    Indicators (annual means over complete years):
      supply                  = q_canal + q_gw
      consumed_fraction       = blue ET / supply           (share of the irrigation supply the crops consumed)
      relative_irrigation_supply RIS = supply / blue ET     (>1: more delivered than consumed)
      relative_water_supply   RWS = (P + supply) / ET       (Levine; ~1 tight, >2 abundant)
      depleted_fraction       = ET / (P + supply)          (Molden: share of gross inflow depleted)
      return_flow_est         = supply − blue ET            (drains, canal seepage, deep percolation of irrigation water)
      gw_needed_min           = max(0, blue ET − supply)    (blue ET the canal cannot explain: pumping or capillary rise)
      drain_closure (if q_drain): P + supply − ET − q_drain − ΔSM — the water not accounted for (deep percolation,
                              seepage to the aquifer, unmetered spills).
    Returns (monthly DataFrame, annual dict).
    """
    _m = lambda x: x if isinstance(x, pd.Series) else to_mcm(x, mask, res)
    df = pd.DataFrame({"P": _m(P), "ET": _m(ET), "ET_green": _m(etrain), "ET_blue": _m(etincr),
                       "SRO": _m(sro), "PERC": _m(perc)})
    idx = df.index
    df["canal"] = q_canal.reindex(idx) if q_canal is not None else np.nan
    df["groundwater"] = q_gw.reindex(idx) if q_gw is not None else 0.0
    df["supply"] = df["canal"] + df["groundwater"]
    df["return_flow_est"] = df["supply"] - df["ET_blue"]
    df["blue_exceeds_supply"] = df["ET_blue"] > df["supply"] * 1.0001
    if q_drain is not None:
        df["drain"] = q_drain.reindex(idx)
        dsm = _m(sm).diff().fillna(0.0) if sm is not None else 0.0
        df["drain_closure"] = df["P"] + df["supply"] - df["ET"] - df["drain"] - dsm
    need = (lambda g: g["canal"].notna().all()) if q_canal is not None else (lambda g: True)
    full = df.groupby(idx.year).filter(lambda g: len(g) == 12 and need(g))
    if full.empty:
        full = df.dropna(subset=["canal"]) if q_canal is not None else df
        nyears = max(len(full) / 12.0, 1e-9)
        A = full.drop(columns=["blue_exceeds_supply"]).sum() / nyears
    else:
        A = full.drop(columns=["blue_exceeds_supply"]).groupby(full.index.year).sum().mean()
    sup, blue = float(A.get("supply", np.nan)), float(A["ET_blue"])
    ann = {k: float(A[k]) for k in A.index}
    ann.update({
        "years_used": int(len(full) // 12) if len(full) else 0,
        "consumed_fraction": blue / sup if sup else float("nan"),
        "relative_irrigation_supply": sup / blue if blue else float("nan"),
        "relative_water_supply": (float(A["P"]) + sup) / float(A["ET"]) if A["ET"] else float("nan"),
        "depleted_fraction": float(A["ET"]) / (float(A["P"]) + sup) if (A["P"] + sup) else float("nan"),
        "gw_needed_min": max(0.0, blue - sup) if np.isfinite(sup) else float("nan"),
        "months_blue_exceeds_supply": int(df["blue_exceeds_supply"].sum()),
    })
    return df, ann


def zone_table(cubes, zones, res, lu=None, ndm=None, crop_classes=(6, 8)):
    """Per-zone indicators (head / middle / tail, or any reach polygons) — annual means.
    cubes: dict with monthly mm cubes 'P', 'ET', 'etincr' (and optionally 'etrain').
    Reports area, crop share, depths (mm/yr), blue ET volume and its share, uniformity of blue ET over
    cropland (CV: lower = fairer distribution) and, with ndm, water productivity (ndm units per m3 of ET)."""
    codes = {int(k): v for k, v in json.loads(zones.attrs.get("codes", "{}")).items()} or \
            {int(c): f"Zone {int(c)}" for c in np.unique(zones.values) if c > 0}
    yd, xd = zones.dims[-2], zones.dims[-1]
    nyr = lambda da: da.sizes["time"] / 12.0
    rows, tot_blue = [], None
    for c, name in codes.items():
        z = zones == c
        crop = z & lu.isin(list(crop_classes)) if lu is not None else z
        r = {"zone": name, "area_km2": float(z.sum()) * res * res / 1e6}
        if lu is not None:
            r["crop_share_pct"] = 100.0 * float(crop.sum()) / max(float(z.sum()), 1.0)
        for k, lab in (("P", "P_mm"), ("ET", "ET_mm"), ("etrain", "ET_green_mm"), ("etincr", "ET_blue_mm")):
            if k in cubes:
                r[lab] = float(cubes[k].where(z).sum("time").where(z).mean()) / nyr(cubes[k])
        r["ET_blue_MCM"] = _annual_mean_vol(cubes["etincr"], z, res)
        bl = (cubes["etincr"].sum("time") / nyr(cubes["etincr"])).where(crop).values
        bl = bl[np.isfinite(bl)]
        r["blue_ET_CV_crop"] = float(np.std(bl) / np.mean(bl)) if bl.size and np.mean(bl) > 0 else float("nan")
        if ndm is not None:
            area = float(res) ** 2
            bio = float(ndm.where(crop).sum()) * area / nyr(ndm)
            et_m3 = _annual_mean_vol(cubes["ET"], crop, res) * 1e6
            r["WP_crop"] = bio / et_m3 if et_m3 else float("nan")
        rows.append(r)
    df = pd.DataFrame(rows).set_index("zone")
    df["ET_blue_share_pct"] = 100.0 * df["ET_blue_MCM"] / df["ET_blue_MCM"].sum()
    return df


# ===================== Gauge upstream of the outlet =====================
def gauge_submask(dem_utm, lon, lat, gridspec, basin_mask, utm="EPSG:32644", acc_min=3000,
                  prefix="gauge_mask", whole_if=0.98):
    """Sub-basin draining to a discharge gauge, on the WA+ grid, inside the basin mask.

    Use it when the accounting outlet is DOWNSTREAM of the gauge: compare and calibrate the model on the
    gauge's own sub-basin, then apply the parameters to the whole basin. Writes <prefix>_30m.tif,
    <prefix>_300m.tif and <prefix>.nc. Returns (mask DataArray on basin_mask's coordinates, info dict):
      info['gauged_fraction'] — share of the basin cells upstream of the gauge;
      info['whole_basin']     — True when that share >= whole_if (gauge ≈ outlet: use the basin mask as is);
      info['snap_km']         — how far the gauge moved to reach a stream (check it if > 1 km).
    """
    r = delineate(dem_utm, lon, lat, utm, acc_min=acc_min, out=f"{prefix}_30m.tif")
    g = warp_mask(f"{prefix}_30m.tif", gridspec, utm, tif=f"{prefix}_300m.tif", nc=f"{prefix}.nc")
    yd, xd = basin_mask.dims[-2], basin_mask.dims[-1]
    if g.shape != basin_mask.shape:
        raise ValueError(f"gauge mask grid {g.shape} differs from the basin grid {basin_mask.shape}")
    g = g.rename({g.dims[-2]: yd, g.dims[-1]: xd}).assign_coords({yd: basin_mask[yd].values, xd: basin_mask[xd].values})
    g = xr.where((g == 1) & (basin_mask == 1), 1, 0).astype("uint8"); g.name = "gauge_mask"
    n_g, n_b = int(g.sum()), int((basin_mask == 1).sum())
    res = float(gridspec["res"])
    info = {"gauge_lonlat": [float(lon), float(lat)], "acc_min": int(acc_min),
            "area_gauged_km2": n_g * res * res / 1e6, "area_basin_km2": n_b * res * res / 1e6,
            "gauged_fraction": n_g / n_b if n_b else float("nan"),
            "snap_km": float(np.hypot(r["snap"][0] - r["gauge"][0], r["snap"][1] - r["gauge"][1])) / 1000.0}
    info["whole_basin"] = bool(info["gauged_fraction"] >= whole_if)
    g.to_netcdf(f"{prefix}.nc")
    return g, info


# ===================== Several river gauges inside the basin =====================
def _sid(v):
    """Station id as text: 375 -> '375', 339.3 -> '339.3'."""
    f = float(v); return str(int(f)) if f == int(f) else str(f)


def nested_gauges(dem_utm, stations, gridspec, basin_mask, utm="EPSG:32644", acc_min=1000, contain=0.9, workdir=""):
    """Sub-basin of every river gauge, how they nest, and the INCREMENTAL area between each gauge and the
    gauges just upstream of it.

    stations : DataFrame with id, lon, lat (and optionally river, location, area_km2 = published drainage area).
    Returns dict with
      'table'   : one row per gauge — delineated vs published area, snap distance, downstream gauge,
                  upstream gauges, incremental area;
      'masks'   : {id: 0/1 DataArray of the gauge's whole sub-basin};
      'incr'    : int DataArray on the basin grid — code k = incremental area of gauge order[k-1], 0 = ungauged part;
      'order'   : gauge ids from upstream to downstream (routing order).
    Gauge A is upstream of B when at least `contain` of A's cells lie inside B's sub-basin and A is smaller.
    """
    rows, masks = [], {}
    for _, r in stations.iterrows():
        sid = _sid(r["id"])
        try:
            m, info = gauge_submask(dem_utm, float(r["lon"]), float(r["lat"]), gridspec, basin_mask, utm,
                                    acc_min=acc_min, prefix=os.path.join(workdir or "", f"gauge_{sid}"), whole_if=1.01)
        except Exception as e:
            rows.append({"id": sid, "status": f"not delineated: {str(e)[:80]}"}); continue
        if int(m.sum()) == 0:
            rows.append({"id": sid, "status": "outside the basin"}); continue
        masks[sid] = m
        pub = float(r["area_km2"]) if "area_km2" in r and pd.notna(r.get("area_km2")) else np.nan
        rows.append({"id": sid, "river": r.get("river", ""), "location": r.get("location", ""),
                     "area_km2": info["area_gauged_km2"], "published_km2": pub,
                     "area_diff_pct": 100 * (info["area_gauged_km2"] / pub - 1) if pub == pub and pub else np.nan,
                     "snap_km": info["snap_km"], "status": "ok"})
    ids = list(masks)
    n = {i: int(masks[i].sum()) for i in ids}
    inside = {(a, b): float(((masks[a] == 1) & (masks[b] == 1)).sum()) / max(n[a], 1) for a in ids for b in ids if a != b}
    down = {}
    for a in ids:
        cands = [b for b in ids if b != a and n[b] > n[a] and inside[(a, b)] >= contain]
        down[a] = min(cands, key=lambda b: n[b]) if cands else None
    ups = {b: [a for a in ids if down[a] == b] for b in ids}
    order = sorted(ids, key=lambda i: n[i])                        # small (upstream) to large (downstream)
    incr = xr.zeros_like(basin_mask, dtype="int16")
    for k, sid in enumerate(order, 1):
        own = masks[sid] == 1
        for u in ups[sid]:
            own = own & ~(masks[u] == 1)
        incr = xr.where(own & (incr == 0), k, incr)
    incr = incr.where(basin_mask == 1, 0).astype("int16"); incr.name = "incremental_area"
    incr.attrs["codes"] = json.dumps({k: sid for k, sid in enumerate(order, 1)})
    res = float(gridspec["res"])
    tab = pd.DataFrame(rows).set_index("id")
    for sid in ids:
        tab.loc[sid, "downstream"] = down[sid] or ""
        tab.loc[sid, "upstream"] = ", ".join(ups[sid])
        tab.loc[sid, "incremental_km2"] = float((incr == order.index(sid) + 1).sum()) * res * res / 1e6
    tab.loc["ungauged", "incremental_km2"] = float(((incr == 0) & (basin_mask == 1)).sum()) * res * res / 1e6
    return {"table": tab, "masks": masks, "incr": incr, "order": order, "down": down, "ups": ups}


def gauge_series(discharge_csv, ids, dates=None):
    """Observed monthly volumes (MCM) per gauge from discharge_monthly.csv (columns '<id>_MCM')."""
    df = pd.read_csv(discharge_csv, index_col=0, parse_dates=True)
    out = {}
    for sid in ids:
        for col in (f"{sid}_MCM", f"{float(sid):g}_MCM", f"{int(float(sid))}_MCM"):
            if col in df.columns:
                s = df[col].astype(float)
                out[sid] = s.reindex(pd.DatetimeIndex(dates)) if dates is not None else s
                break
    return out


def incremental_balance(nest, cubes, res, q_obs, net_blue=True):
    """Annual water balance of every incremental area (MCM/yr, complete years common to the gauges used).

    For gauge g with upstream gauges U:   ΔQ_obs = Q_g − Σ Q_u        (observed flow generated between them)
    model local outflow = SRO + PERC − blue ET over the incremental area,   P − ET over the same area,
    reach residual = Σ Q_u + local model − Q_g   (> 0: the reach LOSES water — seepage, abstraction, rating error;
                                                   < 0: it GAINS — groundwater inflow, or the model is too dry).
    The local model is unrouted, so a few MCM/yr of residual is just groundwater-store carry-over across the period.
    cubes: dict with monthly mm cubes 'P', 'ET', 'sro', 'perc', 'etincr'.
    """
    codes = {int(k): v for k, v in json.loads(nest["incr"].attrs["codes"]).items()}
    rows = []
    for k, sid in codes.items():
        m = nest["incr"] == k
        mc = lambda da: to_mcm(da, m, res)
        loc = mc(cubes["sro"]) + mc(cubes["perc"]) - (mc(cubes["etincr"]) if net_blue else 0)
        pe = mc(cubes["P"]) - mc(cubes["ET"])
        ups = nest["ups"][sid]
        used = [sid] + ups
        have = all(u in q_obs for u in used)
        r = {"gauge": sid, "upstream": ", ".join(ups) or "—", "incremental_km2": float(m.sum()) * res * res / 1e6}
        if have:
            df = pd.DataFrame({u: q_obs[u] for u in used}).assign(loc=loc, pe=pe).dropna()
            full = df.groupby(df.index.year).filter(lambda g: len(g) == 12)
            if len(full):
                A = full.groupby(full.index.year).sum().mean()
                inflow = sum(A[u] for u in ups)
                r.update({"years": int(len(full) // 12), "Q_obs": A[sid], "Q_in_obs": inflow, "dQ_obs": A[sid] - inflow,
                          "P_minus_ET": A["pe"], "model_local": A["loc"],
                          "reach_residual": inflow + A["loc"] - A[sid]})
                r["dQ_obs_mm"] = 1000 * r["dQ_obs"] / r["incremental_km2"] if r["incremental_km2"] else np.nan
                r["P_minus_ET_mm"] = 1000 * A["pe"] / r["incremental_km2"] if r["incremental_km2"] else np.nan
        if "Q_obs" not in r:
            r.update({"P_minus_ET": float(pe.groupby(pe.index.year).sum().mean()),
                      "model_local": float(loc.groupby(loc.index.year).sum().mean()), "note": "no complete common years of gauge data"})
        rows.append(r)
    return pd.DataFrame(rows).set_index("gauge")


def calibrate_cascade(nest, cubes, res, q_obs, net_blue=True, alphas=np.arange(0.0, 1.001, 0.1), ks=(1, 1.5, 2, 3, 4, 6)):
    """Fit the groundwater store (alpha, k) of every incremental area, upstream to downstream.

    Each gauge is fitted on   Q_g ≈ Σ Q_u(observed) + route(local SRO, PERC, blue ET; alpha, k)
    so an error upstream does not leak into the fit downstream. Then the whole chain is re-run with MODELLED
    inflows (Q_u from the model) to show how well the cascade reproduces each gauge on its own.
    Returns (params DataFrame, {gauge: modelled monthly Series}).
    """
    codes = {int(k): v for k, v in json.loads(nest["incr"].attrs["codes"]).items()}
    loc = {}
    for k, sid in codes.items():
        m = nest["incr"] == k
        loc[sid] = (to_mcm(cubes["sro"], m, res), to_mcm(cubes["perc"], m, res),
                    to_mcm(cubes["etincr"], m, res) if net_blue else None)
    def nse(sim, obs):
        c = sim.index.intersection(obs.dropna().index)
        if len(c) < 12: return np.nan
        o, s_ = obs.loc[c], sim.loc[c]
        return float(1 - ((s_ - o) ** 2).sum() / ((o - o.mean()) ** 2).sum())
    def _bias(sim_, obs):
        if obs is None: return np.nan
        c = sim_.index.intersection(obs.dropna().index)
        return float(100 * (sim_.loc[c].sum() / obs.loc[c].sum() - 1)) if len(c) and obs.loc[c].sum() else np.nan
    params, sim = [], {}
    for sid in nest["order"]:
        sro, perc, blue = loc[sid]; ups = nest["ups"][sid]
        inflow_obs = sum((q_obs[u].reindex(sro.index).fillna(0) for u in ups if u in q_obs), sro * 0)
        best = (0.0, 1.0, np.nan)
        if sid in q_obs:
            for a in alphas:
                for k in ks:
                    q = route_outflow(sro, perc, None, None, alpha=a, k=k, etincr=blue) + inflow_obs
                    v = nse(q, q_obs[sid])
                    if np.isfinite(v) and (not np.isfinite(best[2]) or v > best[2]): best = (round(float(a), 2), k, v)
        a, k, fit = best
        inflow_mod = sum((sim[u] for u in ups if u in sim), sro * 0)
        sim[sid] = route_outflow(sro, perc, None, None, alpha=a, k=k, etincr=blue) + inflow_mod
        params.append({"gauge": sid, "alpha": a, "k": k, "NSE_local_fit": fit,
                       "NSE_cascade": nse(sim[sid], q_obs[sid]) if sid in q_obs else np.nan,
                       "bias_cascade_pct": _bias(sim[sid], q_obs.get(sid))})
    return pd.DataFrame(params).set_index("gauge"), sim


# ===================== HydroSHEDS HydroBASINS (pre-delineated sub-basins) =====================
def hydrobasins_upstream(pairs, seed):
    """All HydroBASINS units draining to `seed` (inclusive). pairs: iterable of (HYBAS_ID, NEXT_DOWN)."""
    from collections import defaultdict, deque
    kids = defaultdict(list)
    for hid, nd in pairs:
        kids[int(nd)].append(int(hid))
    out, q = {int(seed)}, deque([int(seed)])
    while q:
        for k in kids.get(q.popleft(), []):
            if k not in out:
                out.add(k); q.append(k)
    return sorted(out)


def hydrobasins_domain(lon, lat, level=12, bbox=None, upstream=True, out="hydrobasins_basin.geojson", simplify_m=100):
    """Basin from WWF HydroBASINS (WWF/HydroSHEDS/v1/Basins/hybas_<level>, Earth Engine).

    The level-`level` unit containing (lon, lat) is the seed; with upstream=True every unit that drains to it
    (NEXT_DOWN chain) is added, giving the whole catchment above the seed unit's pour point. Units are searched
    inside `bbox` [W, S, E, N] (make it generous enough to hold the whole catchment).
    Writes the dissolved outline to `out` (GeoJSON, EPSG:4326) and returns a summary dict:
      seed HYBAS_ID, its UP_AREA (km², HydroSHEDS' own upstream area), number of units, outline area.
    Levels: 1 (continents) … 12 (≈100–200 km² units). Level 12 puts the pour point closest to a gauge.
    """
    import ee, geopandas as gpd
    from shapely.geometry import shape
    fc = ee.FeatureCollection(f"WWF/HydroSHEDS/v1/Basins/hybas_{int(level)}")
    seed_f = fc.filterBounds(ee.Geometry.Point([float(lon), float(lat)])).first()
    props = ee.Feature(seed_f).toDictionary(["HYBAS_ID", "NEXT_DOWN", "UP_AREA", "SUB_AREA", "PFAF_ID", "MAIN_BAS"]).getInfo()
    if not props:
        raise ValueError(f"no HydroBASINS level-{level} unit at {lon}, {lat}")
    seed = int(props["HYBAS_ID"])
    ids = [seed]
    if upstream:
        area = ee.Geometry.Rectangle(bbox) if bbox else ee.Feature(seed_f).geometry().buffer(200000)
        pairs = fc.filterBounds(area).reduceColumns(ee.Reducer.toList(2), ["HYBAS_ID", "NEXT_DOWN"]).get("list").getInfo()
        ids = hydrobasins_upstream(pairs, seed)
    sel = fc.filter(ee.Filter.inList("HYBAS_ID", ids))
    geom = sel.geometry().dissolve(maxError=simplify_m).simplify(simplify_m).getInfo()
    gdf = gpd.GeoDataFrame({"HYBAS_ID": [seed], "level": [int(level)], "units": [len(ids)]},
                           geometry=[shape(geom)], crs=4326)
    gdf.to_file(out, driver="GeoJSON")
    a_km2 = float(gdf.to_crs(6933).area.iloc[0]) / 1e6
    return {"seed_HYBAS_ID": seed, "level": int(level), "units": len(ids), "UP_AREA_km2": float(props.get("UP_AREA") or float("nan")),
            "outline_km2": a_km2, "PFAF_ID": props.get("PFAF_ID"), "file": out}


def compare_masks(a, b):
    """Agreement of two 0/1 masks on the same grid: areas (cells), overlap, IoU and the cells only in a / only in b."""
    A, Bm = (np.asarray(a) == 1), (np.asarray(b) == 1)
    inter, union = int((A & Bm).sum()), int((A | Bm).sum())
    return {"cells_a": int(A.sum()), "cells_b": int(Bm.sum()), "overlap": inter,
            "IoU": inter / union if union else float("nan"), "only_a": int((A & ~Bm).sum()), "only_b": int((Bm & ~A).sum())}


def mghydro_domain(lon, lat, precision="high", out="mghydro_basin.geojson", timeout=600):
    """Catchment upstream of (lon, lat) from the Global Watersheds API (M. Heberger, mghydro.com; MERIT-Hydro
    ~90 m flow network + MERIT-Basins). Experimental service: returns GeoJSON; catchments > 50,000 km² come back
    at low precision; first requests for big catchments can be slow (results are cached on the server).
    Writes the dissolved outline to `out` (EPSG:4326) and returns {'outline_km2', 'file', 'precision'}."""
    import io, requests, geopandas as gpd
    r = requests.get("https://mghydro.com/app/watershed_api",
                     params={"lat": float(lat), "lng": float(lon), "precision": precision}, timeout=timeout)
    r.raise_for_status()
    gdf = gpd.read_file(io.StringIO(r.text))
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)
    gdf = gdf.to_crs(4326)
    geom = gdf.union_all() if hasattr(gdf, "union_all") else gdf.unary_union
    one = gpd.GeoDataFrame({"source": ["Global Watersheds (mghydro, MERIT-Hydro)"]}, geometry=[geom], crs=4326)
    one.to_file(out, driver="GeoJSON")
    return {"outline_km2": float(one.to_crs(6933).area.iloc[0]) / 1e6, "file": out, "precision": precision}


# ---------------------------------------------------------------------------
# Key-free DEM download (Lab 1, DEM_SOURCE = "auto")
# ---------------------------------------------------------------------------
_COP_URL = {
    "glo90": ("https://copernicus-dem-90m.s3.amazonaws.com/Copernicus_DSM_COG_30_{ns}{la:02d}_00_{ew}{lo:03d}_00_DEM/"
              "Copernicus_DSM_COG_30_{ns}{la:02d}_00_{ew}{lo:03d}_00_DEM.tif"),
    "glo30": ("https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{ns}{la:02d}_00_{ew}{lo:03d}_00_DEM/"
              "Copernicus_DSM_COG_10_{ns}{la:02d}_00_{ew}{lo:03d}_00_DEM.tif"),
}


def copernicus_tiles(bbox, product="glo90", url=None):
    """URLs of the 1°×1° Copernicus DEM tiles covering bbox = [W, S, E, N] (deg)."""
    import math
    tmpl = url or _COP_URL[product]
    W, S, E, N = bbox
    out = []
    for la in range(math.floor(S), math.ceil(N)):
        for lo in range(math.floor(W), math.ceil(E)):
            out.append(tmpl.format(ns="N" if la >= 0 else "S", la=abs(la),
                                   ew="E" if lo >= 0 else "W", lo=abs(lo)))
    return out


def fetch_dem_auto(bbox, out, product="glo90", url=None, dtype="int16"):
    """Download a DEM for bbox without any account or key: Copernicus GLO-90 (default) or GLO-30
    Cloud-Optimised GeoTIFFs from the public AWS bucket. Only the bbox window of each tile is read.
    Sea tiles that do not exist are skipped. Writes a lon/lat GeoTIFF (EPSG:4326) to `out`.
    Not hydrologically conditioned — Lab 1 fills it (FILL_DEM)."""
    import os, rasterio
    from rasterio.merge import merge
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
               GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2")
    if os.path.exists("/etc/ssl/certs/ca-certificates.crt"):
        env.setdefault("CURL_CA_BUNDLE", "/etc/ssl/certs/ca-certificates.crt")
    srcs, missing = [], []
    with rasterio.Env(**env):
        for u in copernicus_tiles(bbox, product, url):
            p = u if not u.startswith("http") else "/vsicurl/" + u
            try:
                srcs.append(rasterio.open(p))
            except Exception:
                missing.append(u.rsplit("/", 1)[-1])
        if not srcs:
            raise RuntimeError(f"no {product} DEM tiles reachable for {bbox} — check internet access, "
                               "or use DEM_SOURCE='gee' / 'own'.")
        arr, tr = merge(srcs, bounds=tuple(bbox), nodata=-32768)
        prof = srcs[0].profile.copy()
        for s in srcs: s.close()
    arr = np.where(np.isfinite(arr), arr, -32768)
    if dtype == "int16":
        arr = np.round(arr).astype("int16")
    prof.update(driver="GTiff", height=arr.shape[1], width=arr.shape[2], transform=tr, count=1,
                dtype=arr.dtype, nodata=-32768, compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    for k in ("interleave", "photometric"):
        prof.pop(k, None)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with rasterio.open(out, "w", **prof) as d:
        d.write(arr)
    print(f"  {product.upper()} DEM: {len(srcs)} tile(s), {arr.shape[2]}×{arr.shape[1]} px → {out}"
          + (f" | {len(missing)} sea/missing tile(s) skipped" if missing else ""))
    return out


# ---------------------------------------------------------------------------
# Seasonal accounts (Lab 5 §11): the four sheets for each season
# ---------------------------------------------------------------------------
SEASONS_NEPAL = {"wet (Jun–Sep)": (6, 7, 8, 9), "dry (Oct–May)": (10, 11, 12, 1, 2, 3, 4, 5)}


def _in_months(da, months):
    """Monthly cube (or Series) restricted to the given calendar months."""
    if isinstance(da, pd.Series):
        return da[da.index.month.isin(list(months))]
    return da.sel(time=da["time"].dt.month.isin(list(months)))


def season_total(q, months, complete=True):
    """Mean seasonal total (MCM per season) of a monthly MCM Series; with complete=True only years
    that have every month of the season are used."""
    if q is None:
        return None
    s = _in_months(pd.Series(q).dropna(), months)
    if s.empty:
        return None
    g = s.groupby(s.index.year)
    tot = g.sum()[g.count() == len(months)] if complete else g.sum()
    return float(tot.mean()) if len(tot) else None


def seasonal_accounts(cubes, mask, res, seasons=None, lu=None, ndm=None, T=None, q_routed=None, q_obs=None,
                      efficiency=0.5, wp_classes=(6, 8), ndm_units="kg C", fractions=LU_FRACTIONS,
                      transfers_in=None, transfers_out=None):
    """WA+ Sheets 1–4 for each season (MCM per season, mean over the years of the period).

    seasons  : {name: months}; default SEASONS_NEPAL (wet Jun–Sep, dry Oct–May). Seasons may overlap or
               leave months out; the 'check' compares their sum with the annual account only if they tile the year.
    q_routed : monthly MCM Series of the ROUTED outflow (Lab 4 Q_routed.csv: ALPHA/k groundwater store).
    q_obs    : monthly MCM Series of the gauged outflow (same area as q_routed).
    transfers_in / transfers_out : monthly MCM Series of imports / exports across the basin boundary
               (transfer_terms()['in_basin'/'out_basin']); q_routed must already include them (Lab 4 does).

    Within a season storage does not cancel. Sheet 1 per season therefore reports
        generated outflow  = SRO + PERC − blue ET        (what the land releases that season)
        dS_soil            = P − ET − generated          (soil-moisture change)
        routed outflow     = Q_routed                     (what actually leaves the outlet that season)
        dS_groundwater     = generated − routed           (> 0: the store fills, < 0: it sustains dry-season flow)
        dS_total           = P − ET − routed = dS_soil + dS_groundwater
    Over a year the dS terms sum to ~0, so the seasonal accounts add up to the annual one."""
    seasons = seasons or SEASONS_NEPAL
    out = {}
    for name, months in seasons.items():
        months = tuple(int(m) for m in months)
        sub = {k: _in_months(v, months) for k, v in cubes.items()}
        V = sheet_volumes(sub, mask, res)
        qo = season_total(q_obs, months)
        qr = season_total(q_routed, months)
        tin, tout = season_total(transfers_in, months) or 0.0, season_total(transfers_out, months) or 0.0
        s1 = sheet1_resource_base(V, q_obs=qo if qr is None else None, transfers_in=tin, transfers_out=tout)
        s1["outflow_generated"] = s1["outflow_est"]
        s1["dS_soil"] = s1["storage_change_dS"]
        if qr is not None:
            s1["outflow_routed"] = qr
            s1["dS_groundwater"] = s1["outflow_generated"] - qr
            s1["dS_total"] = V["P"] + tin - V["ET"] - qr - tout
            if qo is not None:
                s1["outflow_observed"] = qo
                s1["outflow_bias_pct"] = 100.0 * (qr - qo) / qo if qo else float("nan")
        r = {"months": list(months), "sheet1": s1}
        if lu is not None:
            r["sheet2"] = sheet2_et(sub["ET"], lu, mask, res, fractions,
                                    T=_in_months(T, months) if T is not None else None)
            r["sheet4"] = sheet4_withdrawals(sub["etincr"], sub["sro"], sub["perc"], lu, mask, res, fractions,
                                             efficiency=efficiency)
            if ndm is not None:
                r["sheet3"] = sheet3_productivity(_in_months(ndm, months), sub["ET"], lu, mask, res,
                                                  classes=wp_classes, units=ndm_units)
        out[name] = r
    return out


def seasonal_table(sa, annual_s1=None):
    """One row per season (MCM per season) + 'sum of seasons' and, if given, the annual account."""
    rows = {}
    for name, r in sa.items():
        s1 = r["sheet1"]
        row = {"months": "-".join(map(str, r["months"])), "P": s1["gross_inflow_P"], "transfers in": s1.get("transfers_in"),
               "ET": s1["ET_depleted"], "transfers out": s1.get("transfers_out"),
               "green ET": s1.get("ET_green"), "blue ET": s1.get("ET_blue"),
               "generated outflow": s1["outflow_generated"], "routed outflow": s1.get("outflow_routed"),
               "observed outflow": s1.get("outflow_observed"), "outflow bias %": s1.get("outflow_bias_pct"),
               "dS soil": s1["dS_soil"], "dS groundwater": s1.get("dS_groundwater"), "dS total": s1.get("dS_total")}
        if "sheet2" in r:
            row.update({"beneficial ET": r["sheet2"]["beneficial"], "non-beneficial ET": r["sheet2"]["non_beneficial"]})
        if "sheet3" in r:
            row["WP"] = r["sheet3"]["WP_physical"]
        if "sheet4" in r:
            row.update({"irrigation consumed": r["sheet4"].get("consumed_blue_ET"),
                        "irrigation withdrawal": r["sheet4"].get("withdrawal_est")})
        rows[name] = row
    df = pd.DataFrame(rows).T
    num = df.drop(columns=["months"]).apply(pd.to_numeric, errors="coerce")
    months = sorted(m for r in sa.values() for m in r["months"])
    if months == list(range(1, 13)):                          # seasons tile the year → they must add up
        tot = num.drop(columns=[c for c in ("outflow bias %", "WP") if c in num]).sum(min_count=1)
        tot["months"] = "1-12"
        df.loc["sum of seasons"] = tot
        if annual_s1 is not None:
            df.loc["annual account"] = {"months": "1-12", "P": annual_s1["gross_inflow_P"], "ET": annual_s1["ET_depleted"],
                                        "transfers in": annual_s1.get("transfers_in"), "transfers out": annual_s1.get("transfers_out"),
                                        "green ET": annual_s1.get("ET_green"), "blue ET": annual_s1.get("ET_blue"),
                                        "generated outflow": annual_s1["outflow_est"], "dS soil": annual_s1["storage_change_dS"]}
    return df


# ---------------------------------------------------------------------------
# Transfers across the basin boundary and hydropower (Lab 4 §5c, Lab 5 Sheet 1 and §11)
# ---------------------------------------------------------------------------
def transfer_terms(transfers, dates, q_natural=None, q_natural_gauge=None):
    """Monthly MCM series of every transfer in `transfers` (Lab 4 CONFIG TRANSFERS) and their totals.

    Each item is a dict:
      name        : label
      kind        : 'import'     water brought INTO the basin (canal/tunnel from another basin)
                    'export'     water taken OUT of the basin (inter-basin canal/tunnel, export hydropower)
                    'hydropower' run-of-river plant: intake → tunnel → powerhouse → tailrace
      data        : measured flow — CSV path, number or Series (see flow_series); for 'hydropower' the
                    plant discharge (if absent it is simulated from q_design_m3s / e_flow_m3s)
      units       : 'm3s' (default) | 'mcm'
      col         : CSV column (default: first numeric)
      above_gauge : True if the off-take / inflow point is upstream of the calibration gauge (default True)
      hydropower only:
      q_design_m3s, e_flow_m3s : design discharge and the e-flow released at the intake
      area_frac   : share of the natural flow (gauge flow if above_gauge, else outlet flow) reaching the intake
      tailrace_in_basin    : False = the powerhouse releases into ANOTHER basin → the diverted water is an export
      tailrace_below_gauge : True = intake above the gauge, tailrace between gauge and outlet → the gauge misses it
    q_natural / q_natural_gauge : routed natural flow (MCM/month) at the outlet / at the gauge, needed to simulate
                    a hydropower plant without measured discharge.

    Returns dict(in_basin, out_basin, in_gauge, out_gauge: monthly MCM Series; table: annual means per item;
    hydro: {name: hydropower_reach DataFrame in MCM/month}). Run-of-river hydropower consumes nothing: with the
    tailrace in the basin it changes no account total, only the bypassed reach between intake and tailrace."""
    idx = pd.DatetimeIndex(dates)
    z = pd.Series(0.0, index=idx)
    tot = {k: z.copy() for k in ("in_basin", "out_basin", "in_gauge", "out_gauge")}
    rows, hydro = [], {}
    sec = idx.days_in_month.values * 86400.0 / 1e6                     # m3/s -> MCM/month
    yr = lambda s: float(s.groupby(s.index.year).sum().mean()) if len(s) else 0.0
    for t in transfers or []:
        name, kind = t.get("name", t.get("kind", "transfer")), str(t.get("kind", "")).lower()
        above = bool(t.get("above_gauge", True))
        units = t.get("units", "m3s")
        s = flow_series(t["data"], idx, col=t.get("col"), units=units) if t.get("data") is not None else None
        if s is not None:
            s = s.fillna(0.0)
        effect = ""
        if kind == "import":
            tot["in_basin"] += s
            if above: tot["in_gauge"] += s
            effect = "adds to basin outflow" + (" and the gauge" if above else "")
        elif kind == "export":
            tot["out_basin"] += s
            if above: tot["out_gauge"] += s
            effect = "leaves the basin" + (" above the gauge" if above else " below the gauge")
        elif kind == "hydropower":
            qn = (q_natural_gauge if above and q_natural_gauge is not None else q_natural)
            if qn is not None:
                qn = pd.Series(qn).reindex(idx) * float(t.get("area_frac", 1.0))
            if s is None:                                               # simulate from the design discharge
                if qn is None:
                    raise ValueError(f"{name}: give 'data' (plant discharge) or a routed natural flow to simulate it")
                h = hydropower_reach(qn, float(t.get("q_design_m3s", 0)) * sec, float(t.get("e_flow_m3s", 0)) * sec,
                                     tailrace_in_domain=t.get("tailrace_in_basin", True))
            else:                                                       # measured plant discharge
                qq = qn if qn is not None else s
                h = pd.DataFrame({"flow": qq, "diverted": np.minimum(s, qq.clip(lower=0))})
                h["reach"] = h["flow"] - h["diverted"]
                h["returned"] = h["diverted"] if t.get("tailrace_in_basin", True) else 0.0
                h["downstream"] = h["reach"] + h["returned"]
                ef = float(t.get("e_flow_m3s", 0)) * sec
                h["e_flow_met"] = h["reach"] >= ef - 1e-9
            hydro[name] = h
            s = h["diverted"]
            if not t.get("tailrace_in_basin", True):
                tot["out_basin"] += s
                if above: tot["out_gauge"] += s
                effect = "export: powerhouse outside the basin"
            elif above and t.get("tailrace_below_gauge", False):
                tot["out_gauge"] += s
                effect = "bypasses the gauge (returns below it); basin total unchanged"
            else:
                effect = "returns in the basin: totals unchanged, bypassed reach only"
        else:
            raise ValueError(f"{name}: kind must be 'import', 'export' or 'hydropower'")
        row = {"name": name, "kind": kind, "above_gauge": above, "MCM_per_yr": yr(s), "effect": effect}
        if kind == "hydropower":
            h = hydro[name]
            _below = ~h["e_flow_met"].astype(bool)
            row.update({"months_below_e_flow": int(_below.sum()),                         # incl. naturally low months
                        "months_plant_breaches_e_flow": int((_below & (h["diverted"] > 1e-9)).sum()),
                        "reach_dry_season_MCM": float(h["reach"][h.index.month.isin([12, 1, 2, 3, 4])].groupby(
                            h.index[h.index.month.isin([12, 1, 2, 3, 4])].year).sum().mean())})
        rows.append(row)
    out = {k: v.rename(k) for k, v in tot.items()}
    out["table"] = pd.DataFrame(rows).set_index("name") if rows else pd.DataFrame()
    out["hydro"] = hydro
    return out


def save_transfers(tt, path="transfers_monthly.csv"):
    """Write the monthly totals (and each hydropower reach) to one CSV for Lab 5 / Lab 6."""
    cols = {k: tt[k] for k in ("in_basin", "out_basin", "in_gauge", "out_gauge")}
    for n, h in tt["hydro"].items():
        cols[f"{n}|diverted"] = h["diverted"]; cols[f"{n}|reach"] = h["reach"]
    pd.DataFrame(cols).to_csv(path)
    return path


def load_transfers(path="transfers_monthly.csv"):
    """Inverse of save_transfers → dict of monthly Series (empty dict if the file does not exist)."""
    import os
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return {c: df[c] for c in df.columns}


# ---------------------------------------------------------------------------
# ET by land use: green / blue × beneficial / non-beneficial × managed / natural (Lab 5 §4c)
# ---------------------------------------------------------------------------
def et_by_landuse(ET, etrain, etincr, lu, mask, res, fractions=LU_FRACTIONS, T=None, classes=None):
    """Annual-mean ET (MCM/yr) of every WA+ land-use class, split three ways.

    green ET  = etrain  (ET of rain water held in the soil, incl. intercepted rain)      ┐ green + blue = ET
    blue ET   = etincr  (ET of water from rivers / groundwater / irrigation)             ┘ (Lab 4 hydroloop)
    beneficial ET     = ET × the class's beneficial fraction (LU_FRACTIONS), or the class's transpiration
                        when T (WaPOR L1-T) is given — same rule as sheet2_et, so the totals agree with Sheet 2
    non-beneficial ET = ET − beneficial
    managed / natural = the class's 'managed' flag in LU_FRACTIONS (crops, settlements, reservoirs = managed)

    Returns (table, quadrants):
      table     : DataFrame, one row per class present — name, WA+ category, managed/natural, area, ET, green,
                  blue, beneficial, non-beneficial (MCM/yr), ET and blue ET in mm/yr, blue share of ET (%)
      quadrants : {'beneficial · natural', 'beneficial · managed', 'non-beneficial · natural',
                   'non-beneficial · managed'} in MCM/yr — they add up to total ET.
    The beneficial split is applied to the class's total ET; the green / blue split comes from the hydroloop.
    """
    classes = classes or WAPLUS_CLASSES
    m = (mask == 1)
    area_px = res * res / 1e6                                            # km² per pixel
    rows = []
    for cls, fr in fractions.items():
        mc = m & (lu == cls)                                             # pixels of this class inside the domain
        n = int(mc.sum())
        if n == 0:
            continue
        et = _annual_mean_vol(ET, mc, res)                               # total ET of the class (MCM/yr)
        g = _annual_mean_vol(etrain, mc, res)                            # green part
        b = _annual_mean_vol(etincr, mc, res)                            # blue part
        ben = min(_annual_mean_vol(T, mc, res), et) if T is not None else et * fr["beneficial"]
        a = n * area_px
        cat, name = classes.get(cls, ("?", f"class {cls}"))
        rows.append({"class": cls, "name": name, "WA+ category": cat,
                     "use": "managed" if fr["managed"] else "natural", "area_km2": a,
                     "ET": et, "green ET": g, "blue ET": b, "beneficial": ben, "non-beneficial": et - ben,
                     "ET_mm": 1000 * et / a, "blue_ET_mm": 1000 * b / a,
                     "blue_share_pct": 100 * b / et if et else 0.0})
    tab = pd.DataFrame(rows).set_index("class")
    q = {}
    for use in ("natural", "managed"):
        sel = tab[tab["use"] == use] if len(tab) else tab
        q[f"beneficial · {use}"] = float(sel["beneficial"].sum()) if len(sel) else 0.0
        q[f"non-beneficial · {use}"] = float(sel["non-beneficial"].sum()) if len(sel) else 0.0
    return tab, q


# ============================ Run D helpers (report) ============================
# Builds a Word (.docx) and a Markdown report from the files Run C saves in the case folder.
# Every number in the report is read from those files; the text around the numbers is generated
# from them, so the report always matches the last run. Interpretation is left to the analyst (NOTES).

REPORT_SECTIONS = ("summary", "basin", "sheet1", "sheet2", "sheet34", "seasons", "subbasins",
                   "availability", "checks", "assumptions")

REPORT_LIMITS = [
    "Rainfall is CHIRPS corrected with rain gauges; the correction is weakest at high elevation, where gauges are few.",
    "Actual ET comes from one satellite product (ET_SOURCE); MODIS ET tends to be low on steep forested slopes and in cloudy months.",
    "Calibration fits the timing of outflow (alpha, k); it does not rescale rainfall or ET to match the gauged annual volume.",
    "Green / blue ET depends on a one-layer soil bucket with a fixed root depth per class and an uncertain water-holding capacity.",
    "Beneficial / non-beneficial ET uses set fractions per land-use class: an assumption, not a measurement.",
    "One land-cover map is used for all years; land-use change within the period is not represented.",
    "Monthly time step: floods and daily low flows are not resolved; e-flows are monthly.",
]


def _rd_json(p):
    try:
        with open(p, encoding="utf-8") as fh: return json.load(fh)
    except Exception: return None


def _rd_csv(p, **kw_):
    try: return pd.read_csv(p, **kw_)
    except Exception: return None


def _rd_txt(p):
    try:
        with open(p, encoding="utf-8") as fh: return fh.read().strip()
    except Exception: return None


def report_collect(out_dir):
    """Read every Run B / Run C result in `out_dir` that the report uses. Missing files give None."""
    j = lambda f: _rd_json(os.path.join(out_dir, f))
    c = lambda f, **k: _rd_csv(os.path.join(out_dir, f), **k)
    t = lambda f: _rd_txt(os.path.join(out_dir, f))
    R = {"out_dir": out_dir,
         "sheets": j("wa_sheets_summary.json"), "quadrants": j("wa_et_quadrants.json"),
         "seasonal": c("wa_seasonal_accounts.csv", index_col=0), "et_lu": c("wa_et_by_landuse.csv"),
         "subbasins": c("accounts_by_subbasin.csv"), "util": j("utilisable_summary.json"),
         "statement": t("availability_statement.txt"), "statement_gauge": t("availability_statement_gauge.txt"),
         "params": j("hydroloop_params.json"), "gauge": j("gauge_info.json"), "grid": j("gridspec.json"),
         "et_compare": c("et_compare.csv"), "transfers": c("transfers_table.csv")}
    # study period from the rainfall cube
    R["period"] = None
    for f in ("P_corrected.nc", "P.nc", "ET.nc"):
        p = os.path.join(out_dir, f)
        if os.path.exists(p):
            try:
                with xr.open_dataset(p) as ds:
                    tt = pd.to_datetime(ds["time"].values)
                R["period"] = (tt.min().strftime("%b %Y"), tt.max().strftime("%b %Y"), len(tt)); break
            except Exception: pass
    # basin area (km²)
    a = None
    if R["gauge"]: a = R["gauge"].get("area_basin_km2")
    if not a and R["sheets"]: a = (R["sheets"].get("sheet3_whole_basin") or {}).get("area_km2")
    if not a and R["et_lu"] is not None: a = float(R["et_lu"]["area_km2"].sum())
    R["area_km2"] = a
    R["figures"] = {k: os.path.join(out_dir, f) for k, f in {
        "sheet1": "wa_sheet1.png", "sheet2": "wa_sheet2.png", "sheet3": "wa_sheet3.png", "sheet4": "wa_sheet4.png",
        "et_lu": "wa_et_by_landuse.png", "seasonal": "wa_seasonal.png", "subbasins": "accounts_by_subbasin.png",
        "et_compare": "et_compare.png"}.items() if os.path.exists(os.path.join(out_dir, f))}
    return R


def _f(x, nd=None):
    """Format a number for the report: no decimals from 10 up, one below 10, '—' if missing."""
    try: x = float(x)
    except (TypeError, ValueError): return "—"
    if not np.isfinite(x): return "—"
    if nd is None: nd = 0 if abs(x) >= 10 else 1
    return f"{x:,.{nd}f}"


def _pct(a, b):
    try: return 100.0 * float(a) / float(b) if float(b) else float("nan")
    except (TypeError, ValueError): return float("nan")


def report_findings(R):
    """Key findings as short sentences, each computed from the results (no interpretation)."""
    out = []
    S = R.get("sheets") or {}
    s1, s2, s3, s4 = (S.get(k) or {} for k in ("sheet1", "sheet2", "sheet3", "sheet4"))
    A = R.get("area_km2")
    if s1:
        P = s1.get("gross_inflow", s1.get("gross_inflow_P"))
        mm = f" ({_f(1000 * P / A)} mm/yr)" if A else ""
        out.append(f"Gross inflow is {_f(P)} MCM/yr{mm}. ET consumes {_f(_pct(s1['ET_depleted'], P))} % of it "
                   f"({_f(s1['ET_depleted'])} MCM/yr) and {_f(_pct(s1['outflow_est'], P))} % leaves as outflow "
                   f"({_f(s1['outflow_est'])} MCM/yr).")
        if s1.get("ET_green") is not None and s1.get("ET_blue") is not None:
            out.append(f"Green ET (from soil moisture) is {_f(_pct(s1['ET_green'], s1['ET_depleted']))} % of ET; "
                       f"blue ET (from rivers, groundwater and irrigation) is {_f(s1['ET_blue'])} MCM/yr.")
        if s1.get("outflow_observed") is not None:
            b = s1.get("outflow_bias_pct")
            side = "above" if (b or 0) >= 0 else "below"
            out.append(f"Modelled outflow is {_f(abs(b) if b is not None else None)} % {side} the gauged flow "
                       f"({_f(s1['outflow_observed'])} MCM/yr).")
    if s2:
        out.append(f"{_f(_pct(s2['beneficial'], s2['total']))} % of ET is beneficial and "
                   f"{_f(_pct(s2['managed'], s2['total']))} % occurs on managed land.")
    et_lu = R.get("et_lu")
    if et_lu is not None and len(et_lu):
        top = et_lu.sort_values("ET", ascending=False).iloc[0]
        out.append(f"{top['name']} is the largest consumer: {_f(top['ET'])} MCM/yr, "
                   f"{_f(_pct(top['ET'], et_lu['ET'].sum()))} % of ET.")
    if s3.get("WP_physical") is not None:
        out.append(f"Water productivity on cropland is {_f(s3['WP_physical'], 2)} {s3.get('units', '')}.")
    if s4:
        how = "measured" if s4.get("withdrawal_source") == "measured" else f"estimated at {_f(s4.get('efficiency'), 2)} efficiency"
        out.append(f"Irrigation consumes {_f(s4['consumed_blue_ET'])} MCM/yr of blue water; the withdrawal is "
                   f"{_f(s4['withdrawal_est'])} MCM/yr ({how}).")
    sea = R.get("seasonal")
    if sea is not None and "P" in sea.columns:
        wet = [i for i in sea.index if str(i).startswith("wet")]
        dry = [i for i in sea.index if str(i).startswith("dry")]
        if wet and dry:
            Pw, Pd = sea.loc[wet[0], "P"], sea.loc[dry[0], "P"]
            out.append(f"The wet season brings {_f(_pct(Pw, Pw + Pd))} % of the rainfall.")
            if sea.loc[dry[0], "ET"] > Pd:
                out.append(f"In the dry season ET ({_f(sea.loc[dry[0], 'ET'])} MCM) exceeds rainfall ({_f(Pd)} MCM): "
                           f"it draws on water stored in the wet season.")
    U = R.get("util")
    if U:
        out.append(f"Utilisable flow is {_f(U.get('utilisable_2001'))} MCM/yr under the 2001 e-flow standard and "
                   f"{_f(U.get('utilisable_2026'))} MCM/yr under the 2026 Bill.")
        sc = U.get("scenarios") or {}
        if len(sc) > 1:
            lo, hi = min(sc, key=sc.get), max(sc, key=sc.get)
            out.append(f"Across scenarios it ranges from {_f(sc[lo])} ({lo}) to {_f(sc[hi])} MCM/yr ({hi}).")
    bad = [d["check"] for d in (S.get("diagnostics") or []) if not d.get("ok")]
    if bad:
        out.append("Checks outside their limits: " + "; ".join(bad) + ". See section 8.")
    if (R.get("gauge") or {}).get("gauge_outside_basin"):
        out.append("The calibration gauge lies outside the delineated basin: the outflow comparison is for the whole basin.")
    return out


def _report_tables(R):
    """All report tables as DataFrames (built once, written to both .docx and .md)."""
    T = {}
    S = R.get("sheets") or {}
    s1, s2, s3, s4 = (S.get(k) or {} for k in ("sheet1", "sheet2", "sheet3", "sheet4"))
    if s1:
        rows = [("Rainfall (P)", s1.get("gross_inflow_P")), ("Surface inflow", s1.get("inflow_surface")),
                ("Transfers in", s1.get("transfers_in")), ("Gross inflow", s1.get("gross_inflow", s1.get("gross_inflow_P"))),
                ("ET depleted", s1.get("ET_depleted")), ("  green ET", s1.get("ET_green")), ("  blue ET", s1.get("ET_blue")),
                ("Transfers out", s1.get("transfers_out")), ("Outflow (modelled)", s1.get("outflow_est")),
                ("Outflow (gauged)", s1.get("outflow_observed")), ("Storage change ΔS", s1.get("storage_change_dS"))]
        T["sheet1"] = pd.DataFrame([(k, _f(v)) for k, v in rows if v is not None], columns=["Term", "MCM/yr"])
    q = R.get("quadrants")
    if q:
        T["quadrants"] = pd.DataFrame(
            [("Beneficial", _f(q.get("beneficial · natural")), _f(q.get("beneficial · managed"))),
             ("Non-beneficial", _f(q.get("non-beneficial · natural")), _f(q.get("non-beneficial · managed")))],
            columns=["ET (MCM/yr)", "Natural land", "Managed land"])
    e = R.get("et_lu")
    if e is not None and len(e):
        T["et_lu"] = pd.DataFrame({"Class": e["name"], "Use": e["use"], "Area (km²)": e["area_km2"].map(_f),
                                   "ET": e["ET"].map(_f), "Green ET": e["green ET"].map(_f), "Blue ET": e["blue ET"].map(_f),
                                   "Beneficial": e["beneficial"].map(_f), "ET (mm/yr)": e["ET_mm"].map(_f)})
    if s3 or s4:
        rows = []
        if s3: rows += [("Cropland area (km²)", _f(s3.get("area_km2"))), ("Cropland ET (MCM/yr)", _f((s3.get("ET_m3") or 0) / 1e6)),
                        (f"Water productivity ({s3.get('units', '')})", _f(s3.get("WP_physical"), 2))]
        wb = S.get("sheet3_whole_basin") or {}
        if wb: rows.append((f"Water productivity, whole basin ({wb.get('units', '')})", _f(wb.get("WP_physical"), 2)))
        if s4: rows += [("Irrigation consumed, blue ET (MCM/yr)", _f(s4.get("consumed_blue_ET"))),
                        ("Irrigation efficiency", _f(s4.get("efficiency"), 2)),
                        ("Withdrawal (MCM/yr)", _f(s4.get("withdrawal_est"))),
                        ("Recoverable return flow (MCM/yr)", _f(s4.get("recoverable_return"))),
                        ("Blue ET, other managed land (MCM/yr)", _f(s4.get("blue_ET_other_managed"))),
                        ("Blue ET, natural land (MCM/yr)", _f(s4.get("blue_ET_natural")))]
        T["sheet34"] = pd.DataFrame(rows, columns=["Indicator", "Value"])
    sea = R.get("seasonal")
    if sea is not None and len(sea):
        cols = [c for c in ("P", "ET", "green ET", "blue ET", "routed outflow", "observed outflow",
                            "dS soil", "dS groundwater", "beneficial ET") if c in sea.columns]
        d = sea[cols].copy()
        for c in cols: d[c] = d[c].map(_f)
        d.insert(0, "Season", [str(i) for i in sea.index])
        T["seasons"] = d.reset_index(drop=True)
    sb = R.get("subbasins")
    if sb is not None and len(sb):
        d = sb.copy()
        for c in d.columns[1:]: d[c] = d[c].map(_f)
        T["subbasins"] = d
    U = R.get("util")
    if U:
        rows = [("Mean annual outflow (MCM/yr)", _f(U.get("available_annual"))),
                ("Utilisable, 2001 standard (MCM/yr)", _f(U.get("utilisable_2001"))),
                ("Utilisable, 2026 Bill (MCM/yr)", _f(U.get("utilisable_2026"))),
                ("Dry season utilisable, 2001 (MCM)", _f(U.get("dry_season_2001"))),
                ("Dry season utilisable, 2026 (MCM)", _f(U.get("dry_season_2026")))]
        r = U.get("sensitivity_range_2026")
        if r: rows.append(("Sensitivity range, 2026 (MCM/yr)", f"{_f(r[0])} – {_f(r[1])}"))
        g = U.get("glacier_draw") or {}
        if g.get("ice_MCM"): rows.append(("Glacier ice melt (MCM/yr)", _f(g["ice_MCM"])))
        T["util"] = pd.DataFrame(rows, columns=["Indicator", "Value"])
        sc = U.get("scenarios") or {}
        if sc:
            base = sc.get("Baseline")
            T["scenarios"] = pd.DataFrame([(k, _f(v), _f(_pct(v - base, base)) if base else "—") for k, v in sc.items()],
                                          columns=["Scenario", "Utilisable 2026 (MCM/yr)", "Change vs baseline (%)"])
    dg = S.get("diagnostics")
    if dg:
        T["checks"] = pd.DataFrame([(d["check"], _f(d["value"], 2), _f(d["limit"], 1), "OK" if d["ok"] else "FAIL") for d in dg],
                                   columns=["Check", "Value", "Limit", "Result"])
    P = R.get("params") or {}
    A = S.get("assumptions") or {}
    keys = [("ALPHA", "Groundwater store α"), ("K_REC", "Recession k (months)"), ("CF", "Runoff factor CF"),
            ("AWC", "AWC fallback (m³/m³)"), ("INT_K", "Interception per LAI (mm)"), ("NET_BLUE", "Blue ET taken from outflow"),
            ("SNOW_ON", "Snow model"), ("GLACIER_ON", "Glacier model"), ("DDF", "Degree-day factor (mm/°C/d)"),
            ("TEMP_SOURCE", "Temperature")]
    rows = [(n, str(P[k])) for k, n in keys if k in P]
    rows += [("Beneficial split", str(A.get("beneficial_split", "—"))), ("Irrigation efficiency", str(A.get("IRR_EFFICIENCY", "—"))),
             ("Productivity classes", str(A.get("WP_CLASSES", "—")))]
    if P.get("TRANSFERS"): rows.append(("Transfers", "; ".join(str(t.get("name", t)) for t in P["TRANSFERS"])))
    T["assumptions"] = pd.DataFrame(rows, columns=["Setting", "Value"])
    return T


SECTION_TITLES = {
    "summary": "Summary", "basin": "1 · Basin and data", "sheet1": "2 · Resource base (Sheet 1)",
    "sheet2": "3 · Evapotranspiration (Sheet 2)", "sheet34": "4 · Productivity and withdrawals (Sheets 3 and 4)",
    "seasons": "5 · Wet and dry seasons", "subbasins": "6 · Accounts by sub-basin", "availability": "7 · Water availability",
    "checks": "8 · Quality checks", "assumptions": "9 · Assumptions and limits"}

_SECTION_LEAD = {
    "sheet1": "Where the water goes: inflows, ET, outflow and storage change, as annual means.",
    "sheet2": "Who consumes the water and how usefully: ET split into beneficial / non-beneficial and natural / managed land, "
              "and into green and blue ET by land-use class.",
    "sheet34": "What the water produces on cropland, and how much blue water irrigation takes and returns.",
    "seasons": "Sheet 1 repeated for each season. ΔS is split into soil and groundwater: water stored in the monsoon is "
               "released in the dry months.",
    "subbasins": "Water generated and consumed in each area between gauges.",
    "availability": "Utilisable flow after environmental flows and committed uses, under the 2001 standard and the 2026 Bill.",
    "checks": "Plausibility checks that can fail. A FAIL is explained in the interpretation, not hidden.",
    "assumptions": "Model settings of this run and the main limits of the method."}


def _report_blocks(R, title, basin, author, org, notes, placeholders):
    """The report as an ordered list of blocks: ('h1'|'h2'|'p'|'bullets'|'table'|'fig'|'note', payload)."""
    T = _report_tables(R)
    notes = notes or {}
    B = [("title", title), ("subtitle", " · ".join(x for x in (basin, org, author, pd.Timestamp.today().strftime("%d %B %Y")) if x))]

    def note(key):
        txt = (notes.get(key) or "").strip()
        if txt: B.append(("note", txt))
        elif placeholders: B.append(("placeholder", "[Interpretation: what these numbers mean for the basin; explain any FAIL.]"))

    def sec(key):
        B.append(("h1", SECTION_TITLES[key]))
        if key in _SECTION_LEAD: B.append(("lead", _SECTION_LEAD[key]))

    B.append(("h1", SECTION_TITLES["summary"]))
    B.append(("bullets", report_findings(R)))
    note("summary")

    sec("basin")
    pr = R.get("period")
    lines = []
    if R.get("area_km2"): lines.append(f"Basin area: {_f(R['area_km2'])} km².")
    if pr: lines.append(f"Study period: {pr[0]} to {pr[1]} ({pr[2]} months).")
    g = R.get("grid") or {}
    if g.get("res"): lines.append(f"Accounting grid: {g['res']} m, {g.get('crs', '')}.")
    G = R.get("gauge") or {}
    if G.get("gauge_lonlat"):
        lines.append(f"Calibration gauge at {G['gauge_lonlat'][0]:.4f} °E, {G['gauge_lonlat'][1]:.4f} °N; "
                     f"it drains {_f(100 * (G.get('gauged_fraction') or 0))} % of the basin.")
    B.append(("p", " ".join(lines) or "Basin information not found."))
    B.append(("p", "Data: CHIRPS rainfall corrected with DHM gauges; satellite actual ET; MODIS LAI and GPP; ESA WorldCover "
                   "land cover mapped to nine WA+ classes; ERA5-Land air temperature; SoilGrids soil water capacity; DHM river flow."))
    if "et_compare" in R["figures"]: B.append(("fig", (R["figures"]["et_compare"], "MODIS and WaPOR ET compared")))
    note("basin")

    sec("sheet1")
    if "sheet1" in T: B.append(("table", (T["sheet1"], "Sheet 1 · resource base (MCM/yr)")))
    if "sheet1" in R["figures"]: B.append(("fig", (R["figures"]["sheet1"], "Sheet 1")))
    note("sheet1")

    sec("sheet2")
    if "quadrants" in T: B.append(("table", (T["quadrants"], "ET by use and land type (MCM/yr)")))
    if "et_lu" in T: B.append(("table", (T["et_lu"], "ET by land-use class (MCM/yr unless stated)")))
    for k, cap in (("et_lu", "Green and blue ET by land use"), ("sheet2", "Sheet 2")):
        if k in R["figures"]: B.append(("fig", (R["figures"][k], cap)))
    note("sheet2")

    sec("sheet34")
    if "sheet34" in T: B.append(("table", (T["sheet34"], "Sheets 3 and 4 · key indicators")))
    for k, cap in (("sheet3", "Sheet 3"), ("sheet4", "Sheet 4")):
        if k in R["figures"]: B.append(("fig", (R["figures"][k], cap)))
    note("sheet34")

    if "seasons" in T:
        sec("seasons")
        B.append(("table", (T["seasons"], "Seasonal accounts (MCM per season)")))
        if "seasonal" in R["figures"]: B.append(("fig", (R["figures"]["seasonal"], "Wet and dry season accounts")))
        note("seasons")

    if "subbasins" in T:
        sec("subbasins")
        B.append(("table", (T["subbasins"], "Accounts by sub-basin (MCM/yr unless stated)")))
        if "subbasins" in R["figures"]: B.append(("fig", (R["figures"]["subbasins"], "Accounts by sub-basin")))
        note("subbasins")

    sec("availability")
    for k in ("statement", "statement_gauge"):
        if R.get(k):
            txt = R[k].split("\n", 1)
            B.append(("h2", txt[0].strip().title() if len(txt) > 1 else "Statement"))
            B.append(("p", txt[-1].strip()))
    if "util" in T: B.append(("table", (T["util"], "Utilisable flow")))
    if "scenarios" in T: B.append(("table", (T["scenarios"], "Scenarios")))
    note("availability")

    sec("checks")
    if "checks" in T: B.append(("table", (T["checks"], "Plausibility checks")))
    if G.get("gauge_outside_basin"):
        B.append(("p", "Note: the gauge lies outside the delineated basin, so the whole basin is compared with the gauge."))
    note("checks")

    sec("assumptions")
    B.append(("table", (T["assumptions"], "Settings of this run")))
    B.append(("bullets", REPORT_LIMITS))
    note("assumptions")
    return B


def _write_docx(B, path):
    from docx import Document
    from docx.shared import Cm, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
    for s in doc.sections: s.left_margin = s.right_margin = Cm(2.2)
    width = doc.sections[0].page_width - doc.sections[0].left_margin - doc.sections[0].right_margin
    for kind, x in B:
        if kind == "title": doc.add_heading(x, 0)
        elif kind == "subtitle":
            p = doc.add_paragraph(x); p.runs[0].font.color.rgb = RGBColor(0x59, 0x59, 0x59)
        elif kind == "h1": doc.add_heading(x, 1)
        elif kind == "h2": doc.add_heading(x, 2)
        elif kind == "lead":
            p = doc.add_paragraph(); r = p.add_run(x); r.italic = True
        elif kind == "p": doc.add_paragraph(x)
        elif kind == "bullets":
            for t in x: doc.add_paragraph(t, style="List Bullet")
        elif kind == "note":
            p = doc.add_paragraph(); r = p.add_run("Interpretation. "); r.bold = True; p.add_run(x)
        elif kind == "placeholder":
            p = doc.add_paragraph(); r = p.add_run(x); r.italic = True; r.font.color.rgb = RGBColor(0xC0, 0x50, 0x00)
        elif kind == "table":
            df, cap = x
            c = doc.add_paragraph(); rr = c.add_run(cap); rr.bold = True; rr.font.size = Pt(9.5)
            tb = doc.add_table(rows=1, cols=len(df.columns)); tb.style = "Light Grid Accent 1"
            for i, col in enumerate(df.columns): tb.rows[0].cells[i].text = str(col)
            for _, row in df.iterrows():
                cells = tb.add_row().cells
                for i, v in enumerate(row):
                    cells[i].text = "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else str(v)
                    if i: cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
            for r_ in tb.rows:
                for cell in r_.cells:
                    for p in cell.paragraphs:
                        for run in p.runs: run.font.size = Pt(9)
            doc.add_paragraph()
        elif kind == "fig":
            f, cap = x
            doc.add_picture(f, width=width)
            p = doc.add_paragraph(); r = p.add_run(cap); r.italic = True; r.font.size = Pt(9)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.save(path)
    return path


def _md_table(df):
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows(): out.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    return "\n".join(out)


def _write_md(B, path):
    d = os.path.dirname(os.path.abspath(path))
    L = []
    for kind, x in B:
        if kind == "title": L.append(f"# {x}")
        elif kind == "subtitle": L.append(f"*{x}*")
        elif kind == "h1": L.append(f"## {x}")
        elif kind == "h2": L.append(f"### {x}")
        elif kind == "lead": L.append(f"*{x}*")
        elif kind == "p": L.append(x)
        elif kind == "bullets": L.append("\n".join(f"- {t}" for t in x))
        elif kind == "note": L.append(f"**Interpretation.** {x}")
        elif kind == "placeholder": L.append(f"> {x}")
        elif kind == "table": L.append(f"**{x[1]}**\n\n{_md_table(x[0])}")
        elif kind == "fig": L.append(f"![{x[1]}]({os.path.relpath(x[0], d)})")
    with open(path, "w", encoding="utf-8") as fh: fh.write("\n\n".join(L) + "\n")
    return path


def write_report(out_dir, title="Water accounts (WA+)", basin="", author="", org="", notes=None,
                 placeholders=True, formats=("docx", "md"), name="WA_report"):
    """Write the WA+ report for the case in `out_dir`. Returns {format: path}.
    notes : {section: text} with your interpretation; sections are REPORT_SECTIONS.
    placeholders : True puts an orange '[Interpretation …]' line where a section has no note, to fill in Word."""
    R = report_collect(out_dir)
    if not R.get("sheets"):
        raise FileNotFoundError(f"wa_sheets_summary.json not found in {out_dir}: run Run_C_Accounts first")
    B = _report_blocks(R, title, basin, author, org, notes, placeholders)
    paths = {}
    if "docx" in formats: paths["docx"] = _write_docx(B, os.path.join(out_dir, name + ".docx"))
    if "md" in formats: paths["md"] = _write_md(B, os.path.join(out_dir, name + ".md"))
    return paths
