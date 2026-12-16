"""West Rapti hydromet data preparation for the WA+ labs."""
from __future__ import annotations
import argparse, glob, os, re
import pandas as pd
OUTLET_ID = 375
PRECIP_SHEET = "24h accumulated Precipitation "
def _parse_date(txt):
    for fmt in ("%d/%b/%Y", "%d-%b-%Y", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d"):
        try: return pd.to_datetime(txt, format=fmt)
        except (ValueError, TypeError): pass
    return None
def _parse_dfl(path):
    sid = int(re.search(r"(?i)DFL_(\d+)", os.path.basename(path)).group(1))
    dates, vals = [], []
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if "," not in line: continue
            d, _, v = line.partition(",")
            dt = _parse_date(d.strip())
            if dt is None: continue
            v = v.strip().split(",")[0].strip()
            try: val = float(v) if v not in ("", "-", "NA", "NaN") else float("nan")
            except ValueError: continue
            dates.append(dt); vals.append(val)
    s = pd.Series(vals, index=pd.DatetimeIndex(dates), name=sid).sort_index()
    return s[~s.index.duplicated()]
def discharge_monthly(src, start=None, end=None):
    files = sorted(f for f in glob.glob(os.path.join(src, "**", "*"), recursive=True)
                   if re.match(r"(?i)DFL_\d+.*\.txt$", os.path.basename(f)))
    if not files: raise FileNotFoundError(f"no DFL_*.txt under {src}")
    daily = pd.concat([_parse_dfl(f) for f in files], axis=1)
    if start: daily = daily[daily.index >= pd.Timestamp(start)]
    if end:   daily = daily[daily.index <  pd.Timestamp(end)]
    flow = daily.resample("MS").mean()
    days = flow.index.to_series().dt.daysinmonth.values[:, None]
    vol = flow * days * 86400 / 1e6
    return flow, vol
def _clean_name(col): return re.sub(r"(?i)\s*\(mm\)\s*\(sum\)\s*$", "", str(col)).strip()
def _sheet(xls, *keys):
    """Sheet whose name contains all keys (case- and space-insensitive)."""
    names = pd.ExcelFile(xls).sheet_names
    for n in names:
        if all(k in n.lower().replace(" ", "") for k in keys): return n
    raise ValueError(f"{os.path.basename(xls)}: no sheet like {keys} — sheets are {names}")
def _col(df, *alts):
    low = {str(c).strip().lower(): c for c in df.columns}
    for a in alts:
        if a in low: return low[a]
    raise ValueError(f"missing column {alts[0]!r} — columns are {list(df.columns)}")
def _rain_xlsx(src, fname):
    p = os.path.join(src, "Temp_PPT", fname)
    if os.path.exists(p): return p
    for f in glob.glob(os.path.join(src, "**", "*"), recursive=True):     # any folder / letter case
        if os.path.basename(f).lower() == fname.lower(): return f
    raise FileNotFoundError(f"{fname} not found under {src}")
def _read_rain(src, fname):
    xls = _rain_xlsx(src, fname)
    meta = pd.read_excel(xls, sheet_name=_sheet(xls, "station"))
    meta = meta.rename(columns={_col(meta, "name", "station name"): "Name",
                                _col(meta, "station index", "index", "id", "station id"): "Station Index",
                                _col(meta, "longitude", "lon", "long"): "Longitude",
                                _col(meta, "latitude", "lat"): "Latitude",
                                _col(meta, "elevation", "elev", "altitude"): "Elevation"})
    name2id = {str(n).strip(): int(i) for n, i in zip(meta["Name"], meta["Station Index"])}
    rain = pd.read_excel(xls, sheet_name=_sheet(xls, "precip"))
    tcol = rain.columns[0]; rain[tcol] = pd.to_datetime(rain[tcol], errors="coerce")
    rain = rain.dropna(subset=[tcol]).set_index(tcol)
    ren = {}
    for c in rain.columns:
        nm = _clean_name(c)
        if nm in name2id: ren[c] = name2id[nm]
        else:
            try:                                            # column already named by station id
                k = int(float(nm))
                if k in set(name2id.values()): ren[c] = k
            except ValueError: pass
    if not ren:
        raise ValueError(f"{os.path.basename(xls)}: no rainfall column matches a station name or id")
    return meta, rain[list(ren)].rename(columns=ren).apply(pd.to_numeric, errors="coerce")

def dhm_frames(src, start=None, end=None, min_coverage=0.4, fname="rapti_rain.xlsx"):
    meta, daily = _read_rain(src, fname)
    monthly = daily.resample("MS").sum(min_count=15)
    if start: monthly = monthly[monthly.index >= pd.Timestamp(start)]
    if end:   monthly = monthly[monthly.index <  pd.Timestamp(end)]
    cov = monthly.notna().mean(); good = cov[cov >= min_coverage].index.tolist()
    monthly = monthly[good]
    stations = (meta[meta["Station Index"].isin(good)]
                .rename(columns={"Station Index":"id","Longitude":"lon","Latitude":"lat","Elevation":"elev"})
                [["id","lon","lat","elev"]].reset_index(drop=True))
    monthly.index.name = "date"
    return stations, monthly
def dhm_daily(src, fname="rapti_rain.xlsx"):
    """DAILY gauge precip (mm): index=date, columns=station id — for daily quantile mapping."""
    _, daily = _read_rain(src, fname)
    daily.index.name = "date"
    return daily


# ---------------- finding and installing the HydroMetData pack ----------------
def _walk(base, depth=5):
    base = os.path.abspath(base); d0 = base.count(os.sep)
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if not d.startswith(('.', '__MACOSX')) and not d.startswith('outputs') and d != 'dem_cache']
        if root.count(os.sep) - d0 >= depth: dirs[:] = []
        yield root, dirs, files
def find_pack(*bases, depth=5):
    """Folder that holds the West Rapti pack: the parent of the folder containing rapti_rain.xlsx
    (any letter case). Returns None when not found."""
    for b in bases:
        if not b or not os.path.isdir(b): continue
        for root, _d, files in _walk(b, depth):
            if any(f.lower() == "rapti_rain.xlsx" for f in files):
                return os.path.dirname(root) if os.path.basename(root).lower() == "temp_ppt" else root
    return None
def find_zips(*bases, depth=2):
    """HydroMet zips lying in Drive (e.g. HydroMetData.zip uploaded next to the package)."""
    out = []
    for b in bases:
        if not b or not os.path.isdir(b): continue
        for root, _d, files in _walk(b, depth):
            out += [os.path.join(root, f) for f in files if f.lower().endswith(".zip") and "hydromet" in f.lower()]
    return out
def install_pack(src, dst):
    """Copy the pack into the layout every lab expects:
       dst/Temp_PPT/rapti_rain.xlsx, dst/Temp_PPT/OutsideBasin_Rainfall.xlsx, dst/DailyDischargeRapti/DFL_*.txt"""
    import shutil
    os.makedirs(os.path.join(dst, "Temp_PPT"), exist_ok=True); os.makedirs(os.path.join(dst, "DailyDischargeRapti"), exist_ok=True)
    n = 0
    for f in glob.glob(os.path.join(src, "**", "*"), recursive=True):
        b = os.path.basename(f); lb = b.lower()
        if lb in ("rapti_rain.xlsx", "outsidebasin_rainfall.xlsx"):
            t = os.path.join(dst, "Temp_PPT", "rapti_rain.xlsx" if lb == "rapti_rain.xlsx" else "OutsideBasin_Rainfall.xlsx")
        elif re.match(r"(?i)DFL_\d+.*\.txt$", b):
            t = os.path.join(dst, "DailyDischargeRapti", "DFL_" + re.search(r"(?i)DFL_(\d+)", b).group(1) + ".txt")
        else:
            continue
        if os.path.abspath(f) != os.path.abspath(t):
            shutil.copy(f, t); n += 1
    return n
def describe_pack(src):
    """One-line inventory, for messages."""
    allf = [os.path.basename(f).lower() for f in glob.glob(os.path.join(src, "**", "*"), recursive=True)]
    return (f"rapti_rain.xlsx: {'yes' if 'rapti_rain.xlsx' in allf else 'NO'} | "
            f"OutsideBasin_Rainfall.xlsx: {'yes' if 'outsidebasin_rainfall.xlsx' in allf else 'no'} | "
            f"DFL_*.txt discharge files: {sum(1 for f in allf if re.match(r'dfl_\d+', f))}")


def update_station_coords(dsrc, stations_csv, flow=None):
    """Use the pack's own gauge coordinates (DailyDischargeRapti/Station_Coordinate.csv: ID, River Name, Loaction,
    Lat, Long) in discharge_stations.csv — they are more precise than the 2-decimal values in published reports.
    Adds gauges that are missing; records the years each gauge has data."""
    cf = next((os.path.join(dsrc, f) for f in os.listdir(dsrc) if f.lower() == "station_coordinate.csv"), None)
    if cf is None: return None
    c = pd.read_csv(cf); low = {k.strip().lower(): k for k in c.columns}
    pick = lambda *n: next(low[x] for x in n if x in low)
    c = pd.DataFrame({"id": c[pick("id", "station")].astype(float), "lon": c[pick("long", "lon", "longitude")].astype(float),
                      "lat": c[pick("lat", "latitude")].astype(float),
                      "river": c[pick("river name", "river")].astype(str), "location": c[pick("loaction", "location")].astype(str)})
    st = pd.read_csv(stations_csv) if os.path.exists(stations_csv) else pd.DataFrame(columns=["id", "river", "location", "lon", "lat", "elev", "area_km2", "reliable", "source"])
    st["id"] = st["id"].astype(float)
    for _, r in c.iterrows():
        m = st["id"] == r["id"]
        if m.any():
            st.loc[m, ["lon", "lat"]] = [r["lon"], r["lat"]]
            st.loc[m, "source"] = "coordinates: HydroMetData Station_Coordinate.csv (DHM)"
        else:
            st = pd.concat([st, pd.DataFrame([{**r.to_dict(), "reliable": 1, "source": "HydroMetData Station_Coordinate.csv (DHM)"}])], ignore_index=True)
    if flow is not None:
        yrs = {float(k): flow[k].dropna() for k in flow.columns}
        st["record"] = [f"{yrs[i].index.min():%Y}–{yrs[i].index.max():%Y}" if i in yrs and len(yrs[i]) else "" for i in st["id"]]
    st["id"] = [str(int(v)) if float(v) == int(v) else str(v) for v in st["id"]]
    st.to_csv(stations_csv, index=False)
    print(f"discharge_stations.csv: coordinates of {len(c)} gauges from Station_Coordinate.csv")
    return st
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--out", default=".")
    ap.add_argument("--start", default=None); ap.add_argument("--end", default=None)
    ap.add_argument("--outlet", type=int, default=OUTLET_ID)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    stations, precip = dhm_frames(a.src, a.start, a.end)
    stations.to_csv(os.path.join(a.out,"dhm_stations.csv"), index=False)
    precip.to_csv(os.path.join(a.out,"dhm_precip.csv"))
    print(f"dhm_stations.csv: {len(stations)} gauges | dhm_precip.csv: {precip.shape[0]}x{precip.shape[1]}")
    dsrc = next((os.path.join(a.src, d) for d in os.listdir(a.src) if d.lower() == "dailydischargerapti"), a.src)
    flow, vol = discharge_monthly(dsrc, a.start, a.end)
    flow.add_suffix("_m3s").join(vol.add_suffix("_MCM")).to_csv(os.path.join(a.out,"discharge_monthly.csv"))
    out = a.outlet if a.outlet in flow.columns else flow.columns[-1]
    update_station_coords(dsrc, os.path.join(a.out, "discharge_stations.csv"), discharge_monthly(dsrc)[0])   # full record years
    pd.DataFrame({"flow_m3s":flow[out],"vol_MCM":vol[out]}).to_csv(os.path.join(a.out,"discharge_outlet.csv"))
    print(f"discharge stations {list(flow.columns)} | outlet={out}")
if __name__ == "__main__": main()
