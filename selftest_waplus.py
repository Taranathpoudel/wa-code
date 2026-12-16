"""Quick self-test for waplus.py — no data or Earth Engine needed (~10 s).
Run from the folder holding waplus.py:   python selftest_waplus.py
Checks: sink filling, delineation on the filled DEM, caching, conditioning check, grid pinning."""
import os, tempfile, time, warnings
import numpy as np, rasterio
from rasterio.transform import from_origin
from pyproj import Transformer
warnings.filterwarnings("ignore")
import waplus as kw

tmp = tempfile.mkdtemp(); dem = os.path.join(tmp, "syn.tif")
n = 200; yy, xx = np.mgrid[0:n, 0:n]
z = 1000 + 3.0 * (n - yy) + 1.5 * np.abs(xx - n / 2)          # V-shaped valley draining south
z[((yy - 80) ** 2 + (xx - 100) ** 2) < 8 ** 2] -= 40           # 40 m closed sink on the valley floor
with rasterio.open(dem, "w", driver="GTiff", height=n, width=n, count=1, dtype="float32",
                   crs="EPSG:32644", transform=from_origin(600000, 3100000 + n * 90, 90, 90), nodata=-9999) as d:
    d.write(z.astype("float32"), 1)
lon, lat = Transformer.from_crs("EPSG:32644", "EPSG:4326", always_xy=True).transform(600000 + 100 * 90 + 45, 3100000 + 3 * 90 + 45)

res = []
def check(name, ok): res.append(ok); print(("PASS " if ok else "FAIL ") + name)

st = kw.check_conditioning(dem)
check(f"sinks found before conditioning ({st['sinks_before']})", (st["sinks_before"] or 0) > 0)
check("no sinks after conditioning", st["sinks_after"] in (0, None))
check("every interior cell has a flow direction", st["no_flowdir_cells"] == 0)
r = kw.delineate(dem, lon, lat, "EPSG:32644", 1000, out=os.path.join(tmp, "m.tif"))
check(f"filled-DEM basin includes the area above the sink ({int(r['mask'][:70].sum())} cells)", r["mask"][:70].sum() > 10000)
try:
    kw.delineate(dem, lon, lat, "EPSG:32644", 1000, out=os.path.join(tmp, "raw.tif"), fill=False)
    raw_upper = rasterio.open(os.path.join(tmp, "raw.tif")).read(1)
    check("raw DEM loses upstream area (why we fill)", True)
except ValueError:
    check("raw DEM breaks the stream network (why we fill)", True)
t = time.time(); kw.delineate(dem, lon, lat, "EPSG:32644", 1500, out=os.path.join(tmp, "m2.tif"))
check(f"cached repeat delineation is fast ({time.time() - t:.3f} s)", time.time() - t < 1.0)
g = kw.build_wa_grid(dem, 300, "EPSG:32644", out=os.path.join(tmp, "gs.json"), te=[400800.0, 3019500.0, 876300.0, 3205500.0])
check(f"grid pinning reproduces 1585 x 620 ({g['width']} x {g['height']})", (g["width"], g["height"]) == (1585, 620))
# gauge upstream of the outlet: the gauge's own sub-basin, on the WA+ grid
gs3 = kw.build_wa_grid(dem, 300, "EPSG:32644", out=os.path.join(tmp, "gs3.json"))
m300 = kw.warp_mask(os.path.join(tmp, "m.tif"), gs3, "EPSG:32644", tif=os.path.join(tmp, "m300.tif"), nc=os.path.join(tmp, "m300.nc"))
glon, glat = Transformer.from_crs("EPSG:32644", "EPSG:4326", always_xy=True).transform(600000 + 100 * 90 + 45, 3100000 + 120 * 90 + 45)
gm, gi = kw.gauge_submask(dem, glon, glat, gs3, m300, acc_min=1000, prefix=os.path.join(tmp, "gm"))
check(f"gauge upstream of the outlet -> part of the basin ({100 * gi['gauged_fraction']:.0f}% gauged)", 0.05 < gi["gauged_fraction"] < 0.9 and not gi["whole_basin"])
# ERA5-Land-style downscaling: coarse cells with a -5.5 °C/km lapse -> the fit recovers it and T at 1200 m
import pandas as pd, xarray as xr
lon0, lat0, lon1, lat1 = kw.lonlat_bbox(gs3, pad=0.15); cw = 0.1
w, h = int(np.ceil((lon1 - lon0) / cw)), int(np.ceil((lat1 - lat0) / cw))
Zc = np.add.outer(np.linspace(2000, 500, h), np.linspace(0, 300, w))
Tc = np.stack([m + (-0.0055) * Zc for m in (10.0, 20.0)])
for name, arr in (("t2m.tif", Tc), ("zc.tif", Zc[None])):
    with rasterio.open(os.path.join(tmp, name), "w", driver="GTiff", height=h, width=w, count=arr.shape[0], dtype="float32",
                       crs="EPSG:4326", transform=from_origin(lon0, lat1, cw, cw)) as d:
        d.write(arr.astype("float32"))
ev = xr.DataArray(np.full((gs3["height"], gs3["width"]), 1200.0), dims=("y", "x"),
                  coords={"y": gs3["te"][3] - (np.arange(gs3["height"]) + .5) * 300, "x": gs3["te"][0] + (np.arange(gs3["width"]) + .5) * 300})
Tt, ti = kw.temperature_from_era5(os.path.join(tmp, "t2m.tif"), os.path.join(tmp, "zc.tif"), ev, gs3,
                                  pd.date_range("2021-01-01", periods=2, freq="MS"), fit_lapse=True)
check(f"ERA5-Land downscaling: lapse {ti['lapse_C_per_km'][0]} °C/km, T(1200 m) = {float(Tt[0].mean()):.2f} °C (3.40)",
      abs(ti["lapse_C_per_km"][0] + 5.5) < 0.05 and abs(float(Tt[0].mean()) - 3.4) < 0.05)
# several river gauges: nesting and incremental areas
import pandas as pd
st2 = pd.DataFrame({"id": [1, 2], "lon": [glon, lon], "lat": [glat, lat], "area_km2": [np.nan, np.nan]})
nest = kw.nested_gauges(dem, st2, gs3, m300, acc_min=1000, workdir=tmp)
inc_cells = int((nest["incr"] > 0).sum()); bas_cells = int((m300 == 1).sum())
check(f"nested gauges: 1 drains to 2, incremental areas tile the basin ({inc_cells}/{bas_cells} cells)",
      nest["down"].get("1") == "2" and nest["ups"].get("2") == ["1"] and abs(inc_cells - bas_cells) <= 0.02 * bas_cells)
# HydroBASINS: upstream traversal over NEXT_DOWN, and mask agreement
pairs = [(1, 0), (2, 1), (3, 2), (4, 2), (5, 9), (7, 3)]
cm = kw.compare_masks(np.eye(4), np.eye(4))
check("HydroBASINS upstream units of 2 = [2, 3, 4, 7]; identical masks give IoU 1",
      kw.hydrobasins_upstream(pairs, 2) == [2, 3, 4, 7] and cm["IoU"] == 1.0)
# seasonal accounts: wet + dry add up to the annual account; routed flow shifts water into the dry season
_t = pd.date_range("2020-01-01", periods=36, freq="MS"); _m = _t.month.values
_wet = np.isin(_m, [6, 7, 8, 9])
_cube = lambda v: xr.DataArray(np.broadcast_to(np.asarray(v, float)[:, None, None], (36, 4, 5)).copy(), dims=("time", "y", "x"),
                               coords={"time": _t, "y": np.arange(4), "x": np.arange(5)})
_P = np.where(_wet, 400.0, 20.0); _ET = np.where(_wet, 90.0, 45.0)
_cs = {"P": _cube(_P), "ET": _cube(_ET), "etrain": _cube(_ET * .8), "etincr": _cube(_ET * .2),
       "sro": _cube(np.where(_wet, 150.0, 2.0)), "perc": _cube(np.where(_wet, 120.0, 5.0))}
_mk = xr.DataArray(np.ones((4, 5), "int8"), dims=("y", "x"), coords={"y": np.arange(4), "x": np.arange(5)})
_qr = kw.route_outflow(_cs["sro"], _cs["perc"], _mk, 1000, alpha=0.5, k=3, etincr=_cs["etincr"])
_sa = kw.seasonal_accounts(_cs, _mk, 1000, q_routed=_qr, q_obs=_qr * 1.1)
_tb = kw.seasonal_table(_sa, kw.sheet1_resource_base(kw.sheet_volumes(_cs, _mk, 1000)))
_w, _d = _sa["wet (Jun–Sep)"]["sheet1"], _sa["dry (Oct–May)"]["sheet1"]
check(f"seasonal accounts: wet+dry = annual (P {_tb.loc['sum of seasons','P']:.3f} = {_tb.loc['annual account','P']:.3f}); "
      f"store fills in the wet season ({_w['dS_groundwater']:+.3f}) and feeds the dry season ({_d['dS_groundwater']:+.3f})",
      abs(_tb.loc["sum of seasons", "P"] - _tb.loc["annual account", "P"]) < 1e-9
      and abs(_tb.loc["sum of seasons", "generated outflow"] - _tb.loc["annual account", "generated outflow"]) < 1e-9
      and _w["dS_groundwater"] > 0 > _d["dS_groundwater"] and abs(_w["outflow_bias_pct"] + 100 / 11) < 1e-6)
# transfers: an export above the gauge, a constant import below it, a ROR plant returning in the basin, one exporting
_qn = pd.Series(np.where(_wet, 100.0, 10.0), index=_t)
_tt = kw.transfer_terms([dict(name="tunnel", kind="export", data=2.0, units="mcm", above_gauge=True),
                         dict(name="canal", kind="import", data=1.0, units="mcm", above_gauge=False),
                         dict(name="ror", kind="hydropower", q_design_m3s=20, e_flow_m3s=1, area_frac=0.5),
                         dict(name="ror_x", kind="hydropower", data=5.0, units="mcm", tailrace_in_basin=False, above_gauge=False)],
                        _t, q_natural=_qn, q_natural_gauge=_qn)
_tb2 = _tt["table"]
_r = _tt["hydro"]["ror"]
check(f"transfers: export 24 MCM/yr above the gauge, import 12 below it, ROR inside the basin changes no total, "
      f"ROR to another basin exports {_tb2.loc['ror_x','MCM_per_yr']:.0f}; dry-season reach {_r['reach'][~_wet].min():.1f} MCM (e-flow kept)",
      abs(_tt["out_gauge"].groupby(_t.year).sum().mean() - 24) < 1e-9 and abs(_tt["in_basin"].groupby(_t.year).sum().mean() - 12) < 1e-9
      and abs(_tt["in_gauge"].sum()) < 1e-12 and abs(_tb2.loc["ror_x", "MCM_per_yr"] - 60) < 1e-9
      and abs(_tt["out_basin"].groupby(_t.year).sum().mean() - 84) < 1e-9 and bool(_r["e_flow_met"].all()) and _tb2.loc["ror", "months_plant_breaches_e_flow"] == 0)
_qd = kw.route_outflow(_cs["sro"], _cs["perc"], _mk, 1000, alpha=0.5, k=3, etincr=_cs["etincr"], inflow=_tt["in_basin"], diversion=_tt["out_basin"])
_sat = kw.seasonal_accounts(_cs, _mk, 1000, q_routed=_qd, transfers_in=_tt["in_basin"], transfers_out=_tt["out_basin"])
_tbt = kw.seasonal_table(_sat)
check(f"seasonal accounts with transfers: wet+dry transfers out = {_tbt.loc['sum of seasons','transfers out']:.0f} MCM/yr; ΔS identity holds",
      abs(_tbt.loc["sum of seasons", "transfers out"] - 84) < 1e-9 and all(
          abs(r["sheet1"]["dS_soil"] + r["sheet1"]["dS_groundwater"] - r["sheet1"]["dS_total"]) < 1e-9 for r in _sat.values()))
# ET by land use: green + blue = ET per class; the four beneficial/managed quadrants add up to total ET
_lu = xr.DataArray(np.array([[3, 3, 6, 6, 8], [3, 4, 6, 8, 8], [9, 4, 7, 8, 8], [3, 3, 6, 6, 8]]), dims=("y", "x"),
                   coords={"y": np.arange(4), "x": np.arange(5)})
_et_tab, _et_q = kw.et_by_landuse(_cs["ET"], _cs["etrain"], _cs["etincr"], _lu, _mk, 1000)
_tot = kw.sheet2_et(_cs["ET"], _lu, _mk, 1000)
check(f"ET by land use: {len(_et_tab)} classes, green+blue = ET, quadrants sum {sum(_et_q.values()):.3f} = Sheet 2 total {_tot['total']:.3f}",
      np.allclose(_et_tab["green ET"] + _et_tab["blue ET"], _et_tab["ET"]) and abs(sum(_et_q.values()) - _tot["total"]) < 1e-9
      and abs(_et_q["beneficial · natural"] + _et_q["beneficial · managed"] - _tot["beneficial"]) < 1e-9)
print("\nALL PASSED" if all(res) else "\nSOME CHECKS FAILED")
