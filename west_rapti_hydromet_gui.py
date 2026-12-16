"""West Rapti hydromet data preparation for the WA+ labs — CLI & GUI."""
from __future__ import annotations

import argparse
import ctypes
import glob
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import pandas as pd
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox, ttk

OUTLET_ID = 375
PRECIP_SHEET = "24h accumulated Precipitation "


# ==============================================================================
# Core Hydromet Processing Functions (Preserved & Enhanced)
# ==============================================================================
def _parse_date(txt):
    for fmt in ("%d/%b/%Y", "%d-%b-%Y", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d"):
        try:
            return pd.to_datetime(txt, format=fmt)
        except (ValueError, TypeError):
            pass
    return None


def _parse_dfl(path):
    m = re.search(r"(?i)DFL_(\d+)", os.path.basename(path))
    if not m:
        raise ValueError(f"Expected discharge filename like DFL_<id>.txt, got {os.path.basename(path)}")
    sid = int(m.group(1))
    dates, vals = [], []
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if "," not in line:
                continue
            d, _, v = line.partition(",")
            dt = _parse_date(d.strip())
            if dt is None:
                continue
            v = v.strip().split(",")[0].strip()
            try:
                val = float(v) if v not in ("", "-", "NA", "NaN") else float("nan")
            except ValueError:
                continue
            dates.append(dt)
            vals.append(val)
    s = pd.Series(vals, index=pd.DatetimeIndex(dates), name=sid).sort_index()
    return s[~s.index.duplicated()]


def _resolve_dfl_files(src):
    if isinstance(src, (list, tuple)):
        return sorted(f for f in src if os.path.isfile(f))
    if isinstance(src, str) and ";" in src:
        return sorted(p.strip() for p in src.split(";") if p.strip() and os.path.isfile(p.strip()))
    if isinstance(src, str) and os.path.isfile(src):
        return [src]
    return sorted(
        f for f in glob.glob(os.path.join(src, "**", "*"), recursive=True)
        if re.match(r"(?i)DFL_\d+.*\.txt$", os.path.basename(f))
    )


def discharge_monthly(src, start=None, end=None):
    files = _resolve_dfl_files(src)
    if not files:
        raise FileNotFoundError(f"no DFL_*.txt under {src}")
    daily = pd.concat([_parse_dfl(f) for f in files], axis=1)
    if start:
        daily = daily[daily.index >= pd.Timestamp(start)]
    if end:
        daily = daily[daily.index < pd.Timestamp(end)]
    if daily.empty:
        raise ValueError("No discharge records remain after applying the date range.")
    flow = daily.resample("MS").mean()
    days = flow.index.to_series().dt.daysinmonth.values[:, None]
    vol = flow * days * 86400 / 1e6
    return flow, vol


def _clean_name(col):
    return re.sub(r"(?i)\s*\(mm\)\s*\(sum\)\s*$", "", str(col)).strip()


def _sheet(xls, *keys):
    """Sheet whose name matches exact (case/trim-insensitive) or contains all keys."""
    xl = xls if isinstance(xls, pd.ExcelFile) else pd.ExcelFile(xls)
    names = xl.sheet_names
    if len(keys) == 1:
        target = str(keys[0]).strip().lower()
        for n in names:
            if n.strip().lower() == target:
                return n
    for n in names:
        if all(str(k).lower().replace(" ", "") in n.lower().replace(" ", "") for k in keys):
            return n
    if len(keys) == 1 and str(keys[0]).strip().lower() == PRECIP_SHEET.strip().lower():
        for n in names:
            if "precip" in n.lower().replace(" ", ""):
                return n
    raise ValueError(f"{os.path.basename(str(getattr(xl, 'io', xls)))}: no sheet like {keys} — sheets are {names}")


def _col(df, *alts):
    low = {str(c).strip().lower(): c for c in df.columns}
    for a in alts:
        if a in low:
            return low[a]
    raise ValueError(f"missing column {alts[0]!r} — columns are {list(df.columns)}")


def _rain_xlsx(src, fname):
    if fname and os.path.isfile(fname):
        return fname
    if src:
        p = os.path.join(src, "Temp_PPT", fname)
        if os.path.exists(p):
            return p
        for f in glob.glob(os.path.join(src, "**", "*"), recursive=True):
            if os.path.basename(f).lower() == os.path.basename(fname).lower():
                return f
    raise FileNotFoundError(f"{fname} not found" + (f" under {src}" if src else ""))


def _read_rain(src, fname, station_sheet="station", precip_sheet="precip"):
    xls = _rain_xlsx(src, fname)
    with pd.ExcelFile(xls) as xl:
        meta = pd.read_excel(xl, sheet_name=_sheet(xl, station_sheet))
        meta = meta.rename(columns={
            _col(meta, "name", "station name"): "Name",
            _col(meta, "station index", "index", "id", "station id"): "Station Index",
            _col(meta, "longitude", "lon", "long"): "Longitude",
            _col(meta, "latitude", "lat"): "Latitude",
            _col(meta, "elevation", "elev", "altitude"): "Elevation",
        })
        name2id = {str(n).strip(): int(i) for n, i in zip(meta["Name"], meta["Station Index"])}
        rain = pd.read_excel(xl, sheet_name=_sheet(xl, precip_sheet))
    tcol = rain.columns[0]
    rain[tcol] = pd.to_datetime(rain[tcol], errors="coerce")
    rain = rain.dropna(subset=[tcol]).set_index(tcol)
    ren = {}
    valid_ids = set(name2id.values())
    for c in rain.columns:
        nm = _clean_name(c)
        if nm in name2id:
            ren[c] = name2id[nm]
        else:
            try:
                k = int(float(nm))
                if k in valid_ids:
                    ren[c] = k
            except ValueError:
                pass
    if not ren:
        raise ValueError(f"{os.path.basename(xls)}: no rainfall column matches a station name or id")
    return meta, rain[list(ren)].rename(columns=ren).apply(pd.to_numeric, errors="coerce")


def dhm_frames(
    src,
    start=None,
    end=None,
    min_coverage=0.4,
    fname="rapti_rain.xlsx",
    min_count=15,
    station_sheet="station",
    precip_sheet="precip",
):
    meta, daily = _read_rain(src, fname, station_sheet=station_sheet, precip_sheet=precip_sheet)
    monthly = daily.resample("MS").sum(min_count=int(min_count))
    if start:
        monthly = monthly[monthly.index >= pd.Timestamp(start)]
    if end:
        monthly = monthly[monthly.index < pd.Timestamp(end)]
    if monthly.empty:
        good = []
    else:
        cov = monthly.notna().mean()
        good = cov[cov >= float(min_coverage)].index.tolist()
    monthly = monthly[good]
    stations = (
        meta[meta["Station Index"].isin(good)]
        .rename(columns={"Station Index": "id", "Longitude": "lon", "Latitude": "lat", "Elevation": "elev"})
        [["id", "lon", "lat", "elev"]]
        .reset_index(drop=True)
    )
    monthly.index.name = "date"
    return stations, monthly


def dhm_daily(src, fname="rapti_rain.xlsx", station_sheet="station", precip_sheet="precip"):
    """DAILY gauge precip (mm): index=date, columns=station id — for daily quantile mapping."""
    _, daily = _read_rain(src, fname, station_sheet=station_sheet, precip_sheet=precip_sheet)
    daily.index.name = "date"
    return daily


# ---------------- Finding and Installing the HydroMetData Pack ----------------
def _walk(base, depth=5):
    base = os.path.abspath(base)
    d0 = base.count(os.sep)
    for root, dirs, files in os.walk(base):
        dirs[:] = [
            d for d in dirs
            if not d.startswith((".", "__MACOSX")) and not d.startswith("outputs") and d != "dem_cache"
        ]
        if root.count(os.sep) - d0 >= depth:
            dirs[:] = []
        yield root, dirs, files


def find_pack(*bases, depth=5):
    """Folder that holds the West Rapti pack: the parent of the folder containing rapti_rain.xlsx."""
    for b in bases:
        if not b or not os.path.isdir(b):
            continue
        for root, _d, files in _walk(b, depth):
            if any(f.lower() == "rapti_rain.xlsx" for f in files):
                return os.path.dirname(root) if os.path.basename(root).lower() == "temp_ppt" else root
    return None


def find_zips(*bases, depth=2):
    """HydroMet zips lying in folder/Drive."""
    out = []
    for b in bases:
        if not b or not os.path.isdir(b):
            continue
        for root, _d, files in _walk(b, depth):
            out += [os.path.join(root, f) for f in files if f.lower().endswith(".zip") and "hydromet" in f.lower()]
    return out


def install_pack(src, dst):
    """Copy the pack into the layout every lab expects."""
    os.makedirs(os.path.join(dst, "Temp_PPT"), exist_ok=True)
    os.makedirs(os.path.join(dst, "DailyDischargeRapti"), exist_ok=True)
    n = 0
    for f in glob.glob(os.path.join(src, "**", "*"), recursive=True):
        b = os.path.basename(f)
        lb = b.lower()
        if lb in ("rapti_rain.xlsx", "outsidebasin_rainfall.xlsx"):
            t = os.path.join(dst, "Temp_PPT", "rapti_rain.xlsx" if lb == "rapti_rain.xlsx" else "OutsideBasin_Rainfall.xlsx")
        elif re.match(r"(?i)DFL_\d+.*\.txt$", b):
            t = os.path.join(dst, "DailyDischargeRapti", "DFL_" + re.search(r"(?i)DFL_(\d+)", b).group(1) + ".txt")
        elif lb == "station_coordinate.csv":
            t = os.path.join(dst, "DailyDischargeRapti", "Station_Coordinate.csv")
        else:
            continue
        if os.path.abspath(f) != os.path.abspath(t):
            shutil.copy2(f, t)
            n += 1
    return n


def describe_pack(src, depth=4):
    """One-line inventory, for messages."""
    if not src or not os.path.isdir(src):
        return "Source folder not set or does not exist."
    allf = []
    for _r, _d, files in _walk(src, depth=depth):
        allf.extend(f.lower() for f in files)
    dfl_count = sum(1 for f in allf if re.match(r"dfl_\d+.*\.txt$", f))
    coord_ok = "yes" if "station_coordinate.csv" in allf else "no"
    return (
        f"rapti_rain.xlsx: {'yes' if 'rapti_rain.xlsx' in allf else 'NO'} | "
        f"OutsideBasin_Rainfall.xlsx: {'yes' if 'outsidebasin_rainfall.xlsx' in allf else 'no'} | "
        f"DFL_*.txt files: {dfl_count} | "
        f"Station_Coordinate.csv: {coord_ok}"
    )


def update_station_coords(dsrc, stations_csv, flow=None, coord_file=None):
    """Use the pack's gauge coordinates (Station_Coordinate.csv) in discharge_stations.csv."""
    if coord_file:
        if not os.path.isfile(coord_file):
            raise FileNotFoundError(f"Coordinate CSV not found: {coord_file}")
        cf = coord_file
    else:
        search_dir = dsrc
        if isinstance(dsrc, str) and (";" in dsrc or os.path.isfile(dsrc)):
            first = dsrc.split(";")[0].strip()
            search_dir = os.path.dirname(first)
        elif isinstance(dsrc, (list, tuple)) and dsrc:
            search_dir = os.path.dirname(dsrc[0])
        if not search_dir or not os.path.isdir(search_dir):
            return None
        cf = next((os.path.join(search_dir, f) for f in os.listdir(search_dir) if f.lower() == "station_coordinate.csv"), None)
        if cf is None:
            return None

    c = pd.read_csv(cf)
    low = {k.strip().lower(): k for k in c.columns}
    pick = lambda *n: next(low[x] for x in n if x in low)
    c = pd.DataFrame({
        "id": c[pick("id", "station")].astype(float),
        "lon": c[pick("long", "lon", "longitude")].astype(float),
        "lat": c[pick("lat", "latitude")].astype(float),
        "river": c[pick("river name", "river")].astype(str),
        "location": c[pick("loaction", "location")].astype(str),
    })
    st = (
        pd.read_csv(stations_csv)
        if os.path.exists(stations_csv)
        else pd.DataFrame(columns=["id", "river", "location", "lon", "lat", "elev", "area_km2", "reliable", "source"])
    )
    st["id"] = st["id"].astype(float)
    for _, r in c.iterrows():
        m = st["id"] == r["id"]
        if m.any():
            st.loc[m, ["lon", "lat"]] = [r["lon"], r["lat"]]
            st.loc[m, "source"] = "coordinates: HydroMetData Station_Coordinate.csv (DHM)"
        else:
            st = pd.concat(
                [st, pd.DataFrame([{**r.to_dict(), "reliable": 1, "source": "HydroMetData Station_Coordinate.csv (DHM)"}])],
                ignore_index=True,
            )
    if flow is not None:
        yrs = {float(k): flow[k].dropna() for k in flow.columns}
        st["record"] = [f"{yrs[i].index.min():%Y}–{yrs[i].index.max():%Y}" if i in yrs and len(yrs[i]) else "" for i in st["id"]]
    st["id"] = [str(int(v)) if pd.notna(v) and float(v) == int(v) else str(v) for v in st["id"]]
    st.to_csv(stations_csv, index=False)
    return st


# ==============================================================================
# Unified Pipeline Runner (Shared by CLI & GUI)
# ==============================================================================
def run_pipeline(
    src,
    out=".",
    start=None,
    end=None,
    outlet=OUTLET_ID,
    rain_file="rapti_rain.xlsx",
    dsrc_override="",
    coord_override="",
    min_coverage=0.4,
    min_count=15,
    station_sheet="station",
    precip_sheet=PRECIP_SHEET,
    export_daily=False,
    out_names=None,
    log_fn=print,
    progress_fn=None,
):
    names = {
        "dhm_stations": "dhm_stations.csv",
        "dhm_precip": "dhm_precip.csv",
        "discharge_monthly": "discharge_monthly.csv",
        "discharge_stations": "discharge_stations.csv",
        "discharge_outlet": "discharge_outlet.csv",
        "dhm_daily": "dhm_daily.csv",
    }
    if out_names:
        for k, v in out_names.items():
            if v and str(v).strip():
                names[k] = str(v).strip()

    start = start.strip() if isinstance(start, str) and start.strip() else None
    end = end.strip() if isinstance(end, str) and end.strip() else None
    if start:
        start_ts = pd.Timestamp(start)
    if end:
        end_ts = pd.Timestamp(end)
    if start and end and start_ts >= end_ts:
        raise ValueError(f"Start date ({start}) must be earlier than End date ({end}).")

    os.makedirs(out, exist_ok=True)
    generated = []

    if progress_fn:
        progress_fn(10, "Reading DHM rainfall workbook...")
    log_fn(f"Reading rainfall data ({rain_file})...")
    stations, precip = dhm_frames(
        src,
        start=start,
        end=end,
        min_coverage=min_coverage,
        fname=rain_file,
        min_count=min_count,
        station_sheet=station_sheet,
        precip_sheet=precip_sheet,
    )
    p_stations = os.path.join(out, names["dhm_stations"])
    p_precip = os.path.join(out, names["dhm_precip"])
    stations.to_csv(p_stations, index=False)
    precip.to_csv(p_precip)
    generated.extend([p_stations, p_precip])
    log_fn(f"{names['dhm_stations']}: {len(stations)} gauges | {names['dhm_precip']}: {precip.shape[0]}x{precip.shape[1]}")
    if len(stations) == 0:
        log_fn("WARNING: 0 rainfall gauges passed the coverage threshold / date filter.")

    if export_daily:
        if progress_fn:
            progress_fn(30, "Exporting daily gauge rainfall...")
        daily_df = dhm_daily(src, fname=rain_file, station_sheet=station_sheet, precip_sheet=precip_sheet)
        p_daily = os.path.join(out, names["dhm_daily"])
        daily_df.to_csv(p_daily)
        generated.append(p_daily)
        log_fn(f"{names['dhm_daily']}: {daily_df.shape[0]}x{daily_df.shape[1]} daily observations saved")

    if progress_fn:
        progress_fn(50, "Parsing DFL_*.txt discharge files...")
    if dsrc_override and str(dsrc_override).strip():
        dsrc = str(dsrc_override).strip()
    elif src and os.path.isdir(src):
        dsrc = next((os.path.join(src, d) for d in os.listdir(src) if d.lower() == "dailydischargerapti"), src)
    else:
        raise FileNotFoundError("Please set either a valid Source Folder (--src) or an explicit Discharge Input.")

    log_fn(f"Loading discharge data from: {dsrc}")
    flow, vol = discharge_monthly(dsrc, start, end)
    p_dmonthly = os.path.join(out, names["discharge_monthly"])
    flow.add_suffix("_m3s").join(vol.add_suffix("_MCM")).to_csv(p_dmonthly)
    generated.append(p_dmonthly)
    log_fn(f"{names['discharge_monthly']}: {flow.shape[0]} months x {flow.shape[1]} stations")

    if progress_fn:
        progress_fn(75, "Updating discharge station coordinates...")
    p_dstations = os.path.join(out, names["discharge_stations"])
    full_flow = flow if (not start and not end) else discharge_monthly(dsrc)[0]
    st_df = update_station_coords(
        dsrc,
        p_dstations,
        full_flow,
        coord_file=coord_override.strip() if coord_override and coord_override.strip() else None,
    )
    if st_df is not None:
        generated.append(p_dstations)
        log_fn(f"{names['discharge_stations']}: coordinates & full record years saved ({len(st_df)} stations)")
    else:
        log_fn("NOTE: Station_Coordinate.csv not found — skipped updating discharge_stations.csv.")

    if progress_fn:
        progress_fn(90, "Writing outlet discharge table...")
    if len(flow.columns) == 0:
        raise ValueError("No valid discharge stations were parsed.")
    used_outlet = outlet if outlet in flow.columns else flow.columns[-1]
    if used_outlet != outlet:
        log_fn(f"NOTE: Requested outlet ID {outlet} not found in {list(flow.columns)}; using {used_outlet} instead.")

    p_outlet = os.path.join(out, names["discharge_outlet"])
    pd.DataFrame({"flow_m3s": flow[used_outlet], "vol_MCM": vol[used_outlet]}).to_csv(p_outlet)
    generated.append(p_outlet)
    log_fn(f"discharge stations {list(flow.columns)} | outlet={used_outlet} -> {names['discharge_outlet']}")

    if progress_fn:
        progress_fn(100, "Completed successfully.")

    return {
        "rain_gauges": len(stations),
        "rain_months": precip.shape[0],
        "discharge_gauges": len(flow.columns),
        "discharge_months": flow.shape[0],
        "outlet": used_outlet,
        "generated_files": generated,
        "out_dir": out,
    }


def main():
    ap = argparse.ArgumentParser(description="West Rapti hydromet data preparation for the WA+ labs.")
    ap.add_argument("--src", help="Hydromet data pack root folder")
    ap.add_argument("--out", default=".", help="Output folder for CSV files")
    ap.add_argument("--start", default=None, help="Inclusive start date (YYYY-MM-DD)")
    ap.add_argument("--end", default=None, help="Exclusive end date (YYYY-MM-DD)")
    ap.add_argument("--outlet", type=int, default=OUTLET_ID, help="Outlet station ID (default 375)")
    ap.add_argument("--gui", action="store_true", help="Launch the graphical user interface")
    a = ap.parse_args()
    if a.gui or not a.src:
        launch_gui(initial_src=a.src or "", initial_out=a.out or ".")
        return
    run_pipeline(src=a.src, out=a.out, start=a.start, end=a.end, outlet=a.outlet)


# ==============================================================================
# Modern Tkinter / ttk GUI
# ==============================================================================
PALETTE = {
    "app_bg": "#F1F5F9",
    "card_bg": "#FFFFFF",
    "border": "#CBD5E1",
    "header_bg": "#0F2942",
    "header_fg": "#FFFFFF",
    "header_sub": "#93C5FD",
    "text": "#0F172A",
    "muted": "#475569",
    "accent": "#0284C7",
    "accent_hover": "#0369A1",
    "teal": "#0D9488",
    "teal_hover": "#0F766E",
    "sec_bg": "#E2E8F0",
    "sec_hover": "#CBD5E1",
    "input_bg": "#FFFFFF",
    "ok_bg": "#DCFCE7",
    "ok_fg": "#166534",
    "warn_bg": "#FEF3C7",
    "warn_fg": "#92400E",
    "err_bg": "#FEE2E2",
    "err_fg": "#991B1B",
    "console_bg": "#0F172A",
    "console_fg": "#E2E8F0",
    "row_alt": "#F8FAFC",
}


class ScrollableFrame(ttk.Frame):
    """Smooth vertically scrollable container with automatic width stretching."""

    def __init__(self, parent, bg=PALETTE["app_bg"]):
        super().__init__(parent, style="App.TFrame")
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, borderwidth=0)
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas, style="App.TFrame")

        self._win_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.vsb.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.vsb.pack(side="right", fill="y")

        self.inner.bind("<Configure>", self._on_inner_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<Enter>", self._bind_wheel)
        self.canvas.bind("<Leave>", self._unbind_wheel)

    def _on_inner_configure(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        self.canvas.itemconfigure(self._win_id, width=event.width)

    def _on_wheel(self, event):
        if self.canvas.winfo_height() >= self.inner.winfo_reqheight():
            return
        if event.num == 4:
            self.canvas.yview_scroll(-2, "units")
        elif event.num == 5:
            self.canvas.yview_scroll(2, "units")
        else:
            delta = -1 if event.delta > 0 else 1
            self.canvas.yview_scroll(delta * 2, "units")

    def _bind_wheel(self, _event=None):
        self.canvas.bind_all("<MouseWheel>", self._on_wheel)
        self.canvas.bind_all("<Button-4>", self._on_wheel)
        self.canvas.bind_all("<Button-5>", self._on_wheel)

    def _unbind_wheel(self, _event=None):
        self.canvas.unbind_all("<MouseWheel>")
        self.canvas.unbind_all("<Button-4>")
        self.canvas.unbind_all("<Button-5>")


class WestRaptiApp:
    def __init__(self, root: tk.Tk, initial_src="", initial_out="."):
        self.root = root
        self.root.title("West Rapti Hydromet Data Preparer — WA+ Labs")
        self.root.configure(bg=PALETTE["app_bg"])

        self._enable_hidpi()
        self._pick_fonts()
        self._setup_styles()
        self._center_window()

        self.msg_queue: queue.Queue = queue.Queue()
        self.running = False
        self._inspect_after_id = None
        self.guide_marks: dict[str, str] = {}
        self.preview_files: dict[str, str] = {}

        self._init_vars(initial_src, initial_out)
        self._build_ui()
        self._refresh_pack_banner()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(80, self._poll_queue)

    # ---------------- Setup & Styling ----------------
    def _enable_hidpi(self):
        if platform.system() == "Windows":
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception:
                pass

    def _pick_fonts(self):
        fams = set(tkfont.families())
        if platform.system() == "Windows":
            ui = "Segoe UI" if "Segoe UI" in fams else "Arial"
            mono = "Cascadia Code" if "Cascadia Code" in fams else ("Consolas" if "Consolas" in fams else "Courier New")
        elif platform.system() == "Darwin":
            ui = "SF Pro Text" if "SF Pro Text" in fams else ("Helvetica Neue" if "Helvetica Neue" in fams else "Arial")
            mono = "SF Mono" if "SF Mono" in fams else ("Menlo" if "Menlo" in fams else "Courier")
        else:
            ui = next((f for f in ("Ubuntu", "Cantarell", "Noto Sans", "DejaVu Sans") if f in fams), "TkDefaultFont")
            mono = next((f for f in ("JetBrains Mono", "Ubuntu Mono", "DejaVu Sans Mono") if f in fams), "TkFixedFont")

        self.font_ui = (ui, 10)
        self.font_ui_sm = (ui, 9)
        self.font_ui_bold = (ui, 10, "bold")
        self.font_card = (ui, 11, "bold")
        self.font_title = (ui, 15, "bold")
        self.font_sub = (ui, 9)
        self.font_mono = (mono, 9)

    def _setup_styles(self):
        s = ttk.Style()
        try:
            s.theme_use("clam")
        except tk.TclError:
            pass

        s.configure(".", font=self.font_ui, background=PALETTE["app_bg"], foreground=PALETTE["text"])
        s.configure("App.TFrame", background=PALETTE["app_bg"])
        s.configure("Card.TFrame", background=PALETTE["card_bg"])
        s.configure("CardBorder.TFrame", background=PALETTE["border"])
        s.configure("Footer.TFrame", background="#FFFFFF")

        s.configure("Card.TLabel", background=PALETTE["card_bg"], foreground=PALETTE["text"], font=self.font_ui)
        s.configure("CardBold.TLabel", background=PALETTE["card_bg"], foreground=PALETTE["text"], font=self.font_ui_bold)
        s.configure("CardMuted.TLabel", background=PALETTE["card_bg"], foreground=PALETTE["muted"], font=self.font_ui_sm)
        s.configure("CardTitle.TLabel", background=PALETTE["card_bg"], foreground=PALETTE["header_bg"], font=self.font_card)
        s.configure("AppMuted.TLabel", background=PALETTE["app_bg"], foreground=PALETTE["muted"], font=self.font_ui_sm)

        s.configure("Card.TCheckbutton", background=PALETTE["card_bg"], foreground=PALETTE["text"], font=self.font_ui)
        s.map("Card.TCheckbutton", background=[("active", PALETTE["card_bg"])])

        s.configure(
            "Modern.TEntry",
            fieldbackground=PALETTE["input_bg"],
            foreground=PALETTE["text"],
            bordercolor=PALETTE["border"],
            lightcolor=PALETTE["border"],
            darkcolor=PALETTE["border"],
            padding=(8, 5),
        )
        s.map("Modern.TEntry", bordercolor=[("focus", PALETTE["accent"])])

        s.configure(
            "Modern.TCombobox",
            fieldbackground=PALETTE["input_bg"],
            background=PALETTE["sec_bg"],
            foreground=PALETTE["text"],
            bordercolor=PALETTE["border"],
            padding=(7, 4),
        )
        s.map(
            "Modern.TCombobox",
            fieldbackground=[("readonly", PALETTE["input_bg"])],
            bordercolor=[("focus", PALETTE["accent"])],
        )

        # Primary, Teal, and Secondary Flat Buttons
        for name, bg, fg, hov in [
            ("Primary.TButton", PALETTE["accent"], "#FFFFFF", PALETTE["accent_hover"]),
            ("Teal.TButton", PALETTE["teal"], "#FFFFFF", PALETTE["teal_hover"]),
            ("Secondary.TButton", PALETTE["sec_bg"], PALETTE["text"], PALETTE["sec_hover"]),
        ]:
            s.configure(
                name,
                background=bg,
                foreground=fg,
                borderwidth=0,
                focusthickness=0,
                padding=(12, 6),
                font=self.font_ui_bold if fg == "#FFFFFF" else self.font_ui,
            )
            s.map(
                name,
                background=[("disabled", "#CBD5E1"), ("active", hov), ("pressed", hov)],
                foreground=[("disabled", "#64748B")],
            )

        # Notebook tabs
        s.configure("Modern.TNotebook", background=PALETTE["app_bg"], borderwidth=0, tabmargins=(2, 6, 2, 0))
        s.configure(
            "Modern.TNotebook.Tab",
            background=PALETTE["sec_bg"],
            foreground=PALETTE["muted"],
            padding=(16, 8),
            borderwidth=0,
            font=self.font_ui_bold,
        )
        s.map(
            "Modern.TNotebook.Tab",
            background=[("selected", PALETTE["card_bg"]), ("active", "#E8EEF5")],
            foreground=[("selected", PALETTE["header_bg"]), ("active", PALETTE["text"])],
        )

        s.configure(
            "Modern.Horizontal.TProgressbar",
            troughcolor=PALETTE["sec_bg"],
            background=PALETTE["accent"],
            borderwidth=0,
            thickness=8,
        )

        s.configure(
            "Preview.Treeview",
            background="#FFFFFF",
            fieldbackground="#FFFFFF",
            foreground=PALETTE["text"],
            rowheight=24,
            font=self.font_ui_sm,
            borderwidth=0,
        )
        s.configure(
            "Preview.Treeview.Heading",
            background="#E2E8F0",
            foreground=PALETTE["header_bg"],
            font=(self.font_ui[0], 9, "bold"),
            borderwidth=0,
            padding=(6, 5),
        )
        s.map("Preview.Treeview", background=[("selected", "#BAE6FD")], foreground=[("selected", "#0F172A")])

    def _center_window(self):
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        w = min(1080, int(sw * 0.90))
        h = min(780, int(sh * 0.88))
        x = max(0, (sw - w) // 2)
        y = max(0, (sh - h) // 2 - 12)
        self.root.geometry(f"{w}x{h}+{x}+{y}")
        self.root.minsize(840, 580)

    def _init_vars(self, initial_src, initial_out):
        self.var_src = tk.StringVar(value=initial_src)
        self.var_out = tk.StringVar(value=os.path.abspath(initial_out) if initial_out else os.getcwd())
        self.var_rain_file = tk.StringVar(value="rapti_rain.xlsx")
        self.var_dsrc = tk.StringVar(value="")
        self.var_coord_file = tk.StringVar(value="")

        self.var_start = tk.StringVar(value="")
        self.var_end = tk.StringVar(value="")
        self.var_outlet = tk.StringVar(value=str(OUTLET_ID))
        self.var_min_cov = tk.StringVar(value="0.4")
        self.var_min_count = tk.StringVar(value="15")
        self.var_precip_sheet = tk.StringVar(value=PRECIP_SHEET)
        self.var_station_sheet = tk.StringVar(value="station")
        self.var_export_daily = tk.BooleanVar(value=False)

        self.var_out_dhm_stations = tk.StringVar(value="dhm_stations.csv")
        self.var_out_dhm_precip = tk.StringVar(value="dhm_precip.csv")
        self.var_out_dis_monthly = tk.StringVar(value="discharge_monthly.csv")
        self.var_out_dis_stations = tk.StringVar(value="discharge_stations.csv")
        self.var_out_dis_outlet = tk.StringVar(value="discharge_outlet.csv")
        self.var_out_dhm_daily = tk.StringVar(value="dhm_daily.csv")

        self.var_status = tk.StringVar(value="Ready — choose your Hydromet pack folder and click Run Preparation.")
        self.var_pack_info = tk.StringVar(value="Select a Source Pack Folder or browse directly to input files.")

        # Pack Tools vars
        self.var_scan_base = tk.StringVar(value=os.path.expanduser("~"))
        self.var_zip_path = tk.StringVar(value="")
        self.var_install_src = tk.StringVar(value="")
        self.var_install_dst = tk.StringVar(value="")

        # Preview vars
        self.var_preview_choice = tk.StringVar(value="")
        self.var_preview_meta = tk.StringVar(value="No output CSV loaded yet.")
        self.var_guide_search = tk.StringVar(value="")

        self.var_src.trace_add("write", lambda *_: self._schedule_pack_inspect())

    # ---------------- UI Helpers ----------------
    def _make_card(self, parent, title, subtitle=None, pady=(0, 12)):
        outer = ttk.Frame(parent, style="CardBorder.TFrame", padding=1)
        outer.pack(fill="x", padx=16, pady=pady)
        inner = ttk.Frame(outer, style="Card.TFrame", padding=(16, 12))
        inner.pack(fill="both", expand=True)

        hdr = ttk.Frame(inner, style="Card.TFrame")
        hdr.pack(fill="x", pady=(0, 8))
        accent_bar = tk.Frame(hdr, bg=PALETTE["accent"], width=4, height=18)
        accent_bar.pack(side="left", fill="y", padx=(0, 8))
        ttk.Label(hdr, text=title, style="CardTitle.TLabel").pack(side="left")
        if subtitle:
            ttk.Label(hdr, text=f"  —  {subtitle}", style="CardMuted.TLabel").pack(side="left", pady=(2, 0))

        sep = tk.Frame(inner, bg="#E2E8F0", height=1)
        sep.pack(fill="x", pady=(0, 10))
        return inner

    def _build_ui(self):
        # Header Banner
        header = tk.Frame(self.root, bg=PALETTE["header_bg"], padx=20, pady=12)
        header.pack(fill="x")

        left_h = tk.Frame(header, bg=PALETTE["header_bg"])
        left_h.pack(side="left", fill="x", expand=True)
        tk.Label(
            left_h,
            text="West Rapti Hydromet Data Preparer",
            bg=PALETTE["header_bg"],
            fg=PALETTE["header_fg"],
            font=self.font_title,
        ).pack(anchor="w")
        tk.Label(
            left_h,
            text="WA+ Lab Preprocessor  •  DHM Gauge Precipitation & Daily River Discharge Formatter",
            bg=PALETTE["header_bg"],
            fg=PALETTE["header_sub"],
            font=self.font_sub,
        ).pack(anchor="w", pady=(2, 0))

        right_h = tk.Frame(header, bg=PALETTE["header_bg"])
        right_h.pack(side="right")
        self.header_badge = tk.Label(
            right_h,
            text="● Waiting for Source",
            bg="#1E3A5F",
            fg="#E0F2FE",
            font=(self.font_ui[0], 9, "bold"),
            padx=12,
            pady=5,
        )
        self.header_badge.pack(anchor="e")

        # Notebook
        body = ttk.Frame(self.root, style="App.TFrame")
        body.pack(fill="both", expand=True, padx=10, pady=(4, 0))

        self.nb = ttk.Notebook(body, style="Modern.TNotebook")
        self.nb.pack(fill="both", expand=True)

        self.tab_config = ttk.Frame(self.nb, style="App.TFrame")
        self.tab_output = ttk.Frame(self.nb, style="App.TFrame")
        self.tab_tools = ttk.Frame(self.nb, style="App.TFrame")
        self.tab_guide = ttk.Frame(self.nb, style="App.TFrame")

        self.nb.add(self.tab_config, text="  Inputs & Parameters  ")
        self.nb.add(self.tab_output, text="  Log & Data Preview  ")
        self.nb.add(self.tab_tools, text="  Pack Tools  ")
        self.nb.add(self.tab_guide, text="  Field & File Guide  ")

        self._build_config_tab()
        self._build_output_tab()
        self._build_tools_tab()
        self._build_guide_tab()

        # Fixed Bottom Action Bar
        footer_border = tk.Frame(self.root, bg=PALETTE["border"], height=1)
        footer_border.pack(fill="x")
        footer = tk.Frame(self.root, bg="#FFFFFF", padx=18, pady=10)
        footer.pack(fill="x")

        prog_wrap = tk.Frame(footer, bg="#FFFFFF")
        prog_wrap.pack(side="left", fill="x", expand=True, padx=(0, 16))
        self.progress = ttk.Progressbar(prog_wrap, style="Modern.Horizontal.TProgressbar", mode="determinate", maximum=100)
        self.progress.pack(fill="x", pady=(0, 4))
        tk.Label(
            prog_wrap,
            textvariable=self.var_status,
            bg="#FFFFFF",
            fg=PALETTE["muted"],
            font=self.font_ui_sm,
            anchor="w",
        ).pack(fill="x")

        btn_wrap = tk.Frame(footer, bg="#FFFFFF")
        btn_wrap.pack(side="right")
        ttk.Button(btn_wrap, text="Reset Defaults", style="Secondary.TButton", command=self._reset_defaults).pack(side="left", padx=(0, 8))
        ttk.Button(btn_wrap, text="Validate Inputs", style="Secondary.TButton", command=self._validate_action).pack(side="left", padx=(0, 8))
        self.btn_run = ttk.Button(btn_wrap, text="▶  Run Preparation", style="Primary.TButton", command=self._start_run)
        self.btn_run.pack(side="left")

    # ---------------- Tab 1: Inputs & Parameters ----------------
    def _build_config_tab(self):
        scroll = ScrollableFrame(self.tab_config)
        scroll.pack(fill="both", expand=True)
        root = scroll.inner

        # Card 1: Input Folders & Files
        c1 = self._make_card(
            root,
            "Input Sources & Output Folder",
            "Browse folders or pick individual input files directly",
            pady=(14, 12),
        )
        grid1 = ttk.Frame(c1, style="Card.TFrame")
        grid1.pack(fill="x")
        grid1.columnconfigure(1, weight=1)

        def add_path_row(row_idx, label, var, hint, buttons):
            ttk.Label(grid1, text=label, style="CardBold.TLabel").grid(row=row_idx * 2, column=0, sticky="w", padx=(0, 12), pady=(2, 0))
            ttk.Entry(grid1, textvariable=var, style="Modern.TEntry").grid(row=row_idx * 2, column=1, sticky="ew", padx=(0, 8), pady=(2, 0))
            bf = ttk.Frame(grid1, style="Card.TFrame")
            bf.grid(row=row_idx * 2, column=2, sticky="e", pady=(2, 0))
            for idx, (btxt, bcmd, bsty) in enumerate(buttons):
                ttk.Button(bf, text=btxt, style=bsty, command=bcmd).pack(side="left", padx=(0 if idx == 0 else 6, 0))
            ttk.Label(grid1, text=hint, style="CardMuted.TLabel").grid(row=row_idx * 2 + 1, column=1, columnspan=2, sticky="w", pady=(1, 8))

        add_path_row(
            0,
            "Source Pack Folder (--src)",
            self.var_src,
            "Root pack folder containing Temp_PPT/ and DailyDischargeRapti/ (or subfolders with those files).",
            [
                ("Browse Folder...", self._browse_src, "Secondary.TButton"),
                ("Auto-Detect", self._auto_detect_pack, "Teal.TButton"),
            ],
        )
        add_path_row(
            1,
            "Output Folder (--out)",
            self.var_out,
            "Destination directory where generated CSV datasets will be saved.",
            [
                ("Browse Folder...", self._browse_out, "Secondary.TButton"),
                ("Open Folder", self._open_output_dir, "Secondary.TButton"),
            ],
        )
        add_path_row(
            2,
            "Rainfall Workbook (fname)",
            self.var_rain_file,
            "Filename inside Source Pack (e.g. rapti_rain.xlsx, OutsideBasin_Rainfall.xlsx) or full path to any .xlsx file.",
            [
                ("Browse .xlsx...", self._browse_rain_xlsx, "Secondary.TButton"),
                ("Load Sheets", self._load_excel_sheets, "Secondary.TButton"),
            ],
        )
        add_path_row(
            3,
            "Discharge Input (DFL_*.txt)",
            self.var_dsrc,
            "Leave blank to auto-detect DailyDischargeRapti inside Source Folder, or browse a folder / specific DFL_*.txt files.",
            [
                ("Browse Folder...", self._browse_dsrc_folder, "Secondary.TButton"),
                ("Browse DFL Files...", self._browse_dfl_files, "Secondary.TButton"),
            ],
        )
        add_path_row(
            4,
            "Station Coordinates CSV",
            self.var_coord_file,
            "Leave blank to auto-use Station_Coordinate.csv in the discharge folder, or browse to a custom CSV.",
            [
                ("Browse .csv...", self._browse_coord_csv, "Secondary.TButton"),
                ("Clear", lambda: self.var_coord_file.set(""), "Secondary.TButton"),
            ],
        )

        # Pack status banner
        self.pack_banner = tk.Label(
            c1,
            textvariable=self.var_pack_info,
            bg="#F8FAFC",
            fg=PALETTE["muted"],
            font=self.font_ui_sm,
            anchor="w",
            padx=10,
            pady=6,
            relief="flat",
        )
        self.pack_banner.pack(fill="x", pady=(4, 0))

        # Card 2: Processing Values & Worksheet Names
        c2 = self._make_card(
            root,
            "Processing Values & Worksheet Names",
            "Control date window, outlet station, quality thresholds, and Excel sheet names",
        )
        grid2 = ttk.Frame(c2, style="Card.TFrame")
        grid2.pack(fill="x")
        grid2.columnconfigure(1, weight=1)
        grid2.columnconfigure(3, weight=1)

        def add_param(r, col_pair, label, var, hint, widget_kind="entry"):
            c0 = col_pair * 2
            pad_l = 0 if col_pair == 0 else 20
            ttk.Label(grid2, text=label, style="CardBold.TLabel").grid(row=r * 2, column=c0, sticky="w", padx=(pad_l, 10), pady=(2, 0))
            if widget_kind == "combo":
                w = ttk.Combobox(grid2, textvariable=var, style="Modern.TCombobox")
            else:
                w = ttk.Entry(grid2, textvariable=var, style="Modern.TEntry")
            w.grid(row=r * 2, column=c0 + 1, sticky="ew", pady=(2, 0))
            ttk.Label(grid2, text=hint, style="CardMuted.TLabel").grid(row=r * 2 + 1, column=c0 + 1, sticky="w", pady=(1, 8))
            return w

        add_param(0, 0, "Start Date (--start)", self.var_start, "Inclusive YYYY-MM-DD (blank = earliest date)")
        add_param(1, 0, "End Date (--end)", self.var_end, "Exclusive YYYY-MM-DD, i.e. < date (blank = latest)")
        add_param(2, 0, "Outlet Station ID (--outlet)", self.var_outlet, f"Numeric DHM station ID (default {OUTLET_ID})")
        add_param(3, 0, "Min Monthly Coverage", self.var_min_cov, "0.0–1.0 fraction of valid months required (default 0.4)")

        add_param(0, 1, "Min Valid Days / Month", self.var_min_count, "Minimum daily gauges needed per month sum (default 15)")
        self.cb_precip_sheet = add_param(1, 1, "Precipitation Sheet Name", self.var_precip_sheet, "Exact name or keyword (e.g. 'precip')", widget_kind="combo")
        self.cb_station_sheet = add_param(2, 1, "Station Metadata Sheet", self.var_station_sheet, "Exact name or keyword (default 'station')", widget_kind="combo")

        chk = ttk.Checkbutton(
            grid2,
            text="Also export unaggregated daily gauge rainfall (dhm_daily.csv)",
            variable=self.var_export_daily,
            style="Card.TCheckbutton",
            command=self._toggle_daily_entry,
        )
        chk.grid(row=6, column=2, columnspan=2, sticky="w", padx=(20, 0), pady=(4, 0))

        # Card 3: Output File Names
        c3 = self._make_card(
            root,
            "Output CSV Filenames",
            "Customize the names of generated CSV tables inside your Output Folder",
            pady=(0, 16),
        )
        grid3 = ttk.Frame(c3, style="Card.TFrame")
        grid3.pack(fill="x")
        grid3.columnconfigure(1, weight=1)
        grid3.columnconfigure(3, weight=1)

        out_fields = [
            (0, 0, "Rain Stations CSV", self.var_out_dhm_stations, "Filtered DHM rainfall gauge coordinates"),
            (1, 0, "Monthly Rainfall CSV", self.var_out_dhm_precip, "Monthly gauge precipitation totals (mm)"),
            (2, 0, "Monthly Discharge CSV", self.var_out_dis_monthly, "Monthly flow (m3/s) & volume (MCM)"),
            (0, 1, "Discharge Stations CSV", self.var_out_dis_stations, "Discharge station metadata & record years"),
            (1, 1, "Outlet Discharge CSV", self.var_out_dis_outlet, "Single-station outlet flow & volume series"),
            (2, 1, "Daily Rainfall CSV", self.var_out_dhm_daily, "Optional daily gauge matrix (if enabled above)"),
        ]
        self.entry_out_daily = None
        for r, cp, lbl, var, hnt in out_fields:
            c0 = cp * 2
            pad_l = 0 if cp == 0 else 20
            ttk.Label(grid3, text=lbl, style="CardBold.TLabel").grid(row=r * 2, column=c0, sticky="w", padx=(pad_l, 10), pady=(2, 0))
            ent = ttk.Entry(grid3, textvariable=var, style="Modern.TEntry")
            ent.grid(row=r * 2, column=c0 + 1, sticky="ew", pady=(2, 0))
            ttk.Label(grid3, text=hnt, style="CardMuted.TLabel").grid(row=r * 2 + 1, column=c0 + 1, sticky="w", pady=(1, 7))
            if lbl == "Daily Rainfall CSV":
                self.entry_out_daily = ent
        self._toggle_daily_entry()

    # ---------------- Tab 2: Log & Data Preview ----------------
    def _build_output_tab(self):
        wrap = ttk.Frame(self.tab_output, style="App.TFrame", padding=(16, 12))
        wrap.pack(fill="both", expand=True)

        # Summary metric strip
        metrics_row = ttk.Frame(wrap, style="App.TFrame")
        metrics_row.pack(fill="x", pady=(0, 10))
        self.metric_vars = {}
        cards_spec = [
            ("rain_gauges", "Retained Rain Gauges", "—", PALETTE["accent"]),
            ("rain_months", "Rainfall Months", "—", PALETTE["teal"]),
            ("dis_gauges", "Discharge Stations", "—", "#4F46E5"),
            ("outlet", "Active Outlet ID", str(OUTLET_ID), "#0F766E"),
        ]
        for idx, (key, title, init_val, color) in enumerate(cards_spec):
            border = ttk.Frame(metrics_row, style="CardBorder.TFrame", padding=1)
            border.pack(side="left", fill="x", expand=True, padx=(0 if idx == 0 else 8, 0))
            card = tk.Frame(border, bg="#FFFFFF", padx=12, pady=8)
            card.pack(fill="both", expand=True)
            tk.Label(card, text=title, bg="#FFFFFF", fg=PALETTE["muted"], font=self.font_ui_sm, anchor="w").pack(fill="x")
            v = tk.StringVar(value=init_val)
            self.metric_vars[key] = v
            tk.Label(card, textvariable=v, bg="#FFFFFF", fg=color, font=(self.font_ui[0], 14, "bold"), anchor="w").pack(fill="x")

        # Vertical PanedWindow: Console Log + CSV Table Preview
        paned = ttk.PanedWindow(wrap, orient="vertical")
        paned.pack(fill="both", expand=True)

        # Top pane: Console Log
        log_border = ttk.Frame(paned, style="CardBorder.TFrame", padding=1)
        log_card = ttk.Frame(log_border, style="Card.TFrame", padding=(12, 10))
        log_card.pack(fill="both", expand=True)

        log_hdr = ttk.Frame(log_card, style="Card.TFrame")
        log_hdr.pack(fill="x", pady=(0, 6))
        ttk.Label(log_hdr, text="Execution Console Log", style="CardTitle.TLabel").pack(side="left")
        ttk.Button(log_hdr, text="Clear Log", style="Secondary.TButton", command=self._clear_log).pack(side="right")

        log_body = ttk.Frame(log_card, style="Card.TFrame")
        log_body.pack(fill="both", expand=True)
        self.log_text = tk.Text(
            log_body,
            height=8,
            bg=PALETTE["console_bg"],
            fg=PALETTE["console_fg"],
            insertbackground="#FFFFFF",
            font=self.font_mono,
            relief="flat",
            padx=10,
            pady=8,
            wrap="word",
            state="disabled",
        )
        log_sb = ttk.Scrollbar(log_body, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_sb.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        log_sb.pack(side="right", fill="y")

        self.log_text.tag_configure("ok", foreground="#4ADE80")
        self.log_text.tag_configure("warn", foreground="#FBBF24")
        self.log_text.tag_configure("err", foreground="#F87171")
        self.log_text.tag_configure("info", foreground="#93C5FD")

        paned.add(log_border, weight=1)

        # Bottom pane: CSV Preview
        prev_border = ttk.Frame(paned, style="CardBorder.TFrame", padding=1)
        prev_card = ttk.Frame(prev_border, style="Card.TFrame", padding=(12, 10))
        prev_card.pack(fill="both", expand=True)

        prev_hdr = ttk.Frame(prev_card, style="Card.TFrame")
        prev_hdr.pack(fill="x", pady=(0, 8))
        ttk.Label(prev_hdr, text="Generated CSV Table Preview", style="CardTitle.TLabel").pack(side="left", padx=(0, 12))
        self.cb_preview = ttk.Combobox(prev_hdr, textvariable=self.var_preview_choice, state="readonly", width=28, style="Modern.TCombobox")
        self.cb_preview.pack(side="left", padx=(0, 8))
        self.cb_preview.bind("<<ComboboxSelected>>", lambda _e: self._load_preview_csv())
        ttk.Button(prev_hdr, text="Refresh", style="Secondary.TButton", command=self._load_preview_csv).pack(side="left", padx=(0, 6))
        ttk.Button(prev_hdr, text="Open CSV Externally", style="Secondary.TButton", command=self._open_selected_csv).pack(side="left", padx=(0, 12))
        ttk.Label(prev_hdr, textvariable=self.var_preview_meta, style="CardMuted.TLabel").pack(side="right")

        tree_wrap = ttk.Frame(prev_card, style="Card.TFrame")
        tree_wrap.pack(fill="both", expand=True)
        self.preview_tree = ttk.Treeview(tree_wrap, style="Preview.Treeview", show="headings")
        vsb = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.preview_tree.yview)
        hsb = ttk.Scrollbar(tree_wrap, orient="horizontal", command=self.preview_tree.xview)
        self.preview_tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.preview_tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        tree_wrap.rowconfigure(0, weight=1)
        tree_wrap.columnconfigure(0, weight=1)
        self.preview_tree.tag_configure("odd", background=PALETTE["row_alt"])
        self.preview_tree.tag_configure("even", background="#FFFFFF")

        paned.add(prev_border, weight=2)

    # ---------------- Tab 3: Pack Tools ----------------
    def _build_tools_tab(self):
        scroll = ScrollableFrame(self.tab_tools)
        scroll.pack(fill="both", expand=True)
        root = scroll.inner

        # Card A: Scan for Packs & Zips
        c_scan = self._make_card(
            root,
            "Locate Hydromet Pack & Zip Archives",
            "Uses find_pack() and find_zips() to discover West Rapti datasets on your computer or Drive",
            pady=(14, 12),
        )
        g_scan = ttk.Frame(c_scan, style="Card.TFrame")
        g_scan.pack(fill="x")
        g_scan.columnconfigure(1, weight=1)

        ttk.Label(g_scan, text="Search Base Folder", style="CardBold.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 12))
        ttk.Entry(g_scan, textvariable=self.var_scan_base, style="Modern.TEntry").grid(row=0, column=1, sticky="ew", padx=(0, 8))
        ttk.Button(g_scan, text="Browse...", style="Secondary.TButton", command=self._browse_scan_base).grid(row=0, column=2, padx=(0, 6))
        ttk.Button(g_scan, text="Scan Folder", style="Primary.TButton", command=self._run_scan_tools).grid(row=0, column=3)

        self.scan_result_text = tk.Text(
            c_scan,
            height=6,
            bg="#F8FAFC",
            fg=PALETTE["text"],
            font=self.font_mono,
            relief="solid",
            borderwidth=1,
            highlightthickness=0,
            padx=10,
            pady=8,
            state="disabled",
        )
        self.scan_result_text.pack(fill="x", pady=(10, 8))

        btn_row1 = ttk.Frame(c_scan, style="Card.TFrame")
        btn_row1.pack(fill="x")
        self._last_found_pack = ""
        ttk.Button(btn_row1, text="Use Detected Pack as Source", style="Teal.TButton", command=self._apply_found_pack).pack(side="left", padx=(0, 8))

        # Card B: Unzip HydroMet Zip
        c_zip = self._make_card(
            root,
            "Extract a HydroMet .zip Archive",
            "Unpack a downloaded HydroMetData.zip directly into a folder",
        )
        g_zip = ttk.Frame(c_zip, style="Card.TFrame")
        g_zip.pack(fill="x")
        g_zip.columnconfigure(1, weight=1)
        ttk.Label(g_zip, text="HydroMet Zip File", style="CardBold.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 12))
        ttk.Entry(g_zip, textvariable=self.var_zip_path, style="Modern.TEntry").grid(row=0, column=1, sticky="ew", padx=(0, 8))
        ttk.Button(g_zip, text="Browse .zip...", style="Secondary.TButton", command=self._browse_zip_file).grid(row=0, column=2, padx=(0, 6))
        ttk.Button(g_zip, text="Extract & Use...", style="Primary.TButton", command=self._extract_zip_pack).grid(row=0, column=3)

        # Card C: Standardize / Install Pack Layout
        c_inst = self._make_card(
            root,
            "Install / Standardize Pack Layout",
            "Copies scattered raw files into WA+ standard Temp_PPT/ and DailyDischargeRapti/ folders",
            pady=(0, 16),
        )
        g_inst = ttk.Frame(c_inst, style="Card.TFrame")
        g_inst.pack(fill="x")
        g_inst.columnconfigure(1, weight=1)

        ttk.Label(g_inst, text="Raw Source Folder", style="CardBold.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 12), pady=(0, 8))
        ttk.Entry(g_inst, textvariable=self.var_install_src, style="Modern.TEntry").grid(row=0, column=1, sticky="ew", padx=(0, 8), pady=(0, 8))
        ttk.Button(g_inst, text="Browse...", style="Secondary.TButton", command=lambda: self._pick_dir(self.var_install_src)).grid(row=0, column=2, pady=(0, 8))

        ttk.Label(g_inst, text="Target Standard Folder", style="CardBold.TLabel").grid(row=1, column=0, sticky="w", padx=(0, 12), pady=(0, 8))
        ttk.Entry(g_inst, textvariable=self.var_install_dst, style="Modern.TEntry").grid(row=1, column=1, sticky="ew", padx=(0, 8), pady=(0, 8))
        ttk.Button(g_inst, text="Browse...", style="Secondary.TButton", command=lambda: self._pick_dir(self.var_install_dst)).grid(row=1, column=2, pady=(0, 8))

        btn_row2 = ttk.Frame(c_inst, style="Card.TFrame")
        btn_row2.pack(fill="x", pady=(4, 0))
        ttk.Button(btn_row2, text="Install Standard Pack Layout", style="Primary.TButton", command=self._run_install_pack).pack(side="left", padx=(0, 8))
        ttk.Button(btn_row2, text="Use Target as Run Source", style="Teal.TButton", command=self._use_installed_as_src).pack(side="left")

    # ---------------- Tab 4: Field & File Guide (Description Tab) ----------------
    def _build_guide_tab(self):
        wrap = ttk.Frame(self.tab_guide, style="App.TFrame", padding=(16, 12))
        wrap.pack(fill="both", expand=True)

        # Navigation & search bar
        nav_border = ttk.Frame(wrap, style="CardBorder.TFrame", padding=1)
        nav_border.pack(fill="x", pady=(0, 10))
        nav = ttk.Frame(nav_border, style="Card.TFrame", padding=(12, 8))
        nav.pack(fill="x")

        ttk.Label(nav, text="Jump to:", style="CardBold.TLabel").pack(side="left", padx=(0, 8))
        sections = [
            ("overview", "Overview"),
            ("inputs", "Folders & Input Files"),
            ("params", "Values & Sheets"),
            ("outputs", "Output CSV Files"),
            ("tools", "Pack Tools"),
        ]
        for key, label in sections:
            ttk.Button(nav, text=label, style="Secondary.TButton", command=lambda k=key: self._jump_guide(k)).pack(side="left", padx=(0, 6))

        search_box = ttk.Frame(nav, style="Card.TFrame")
        search_box.pack(side="right")
        ttk.Label(search_box, text="Find:", style="CardMuted.TLabel").pack(side="left", padx=(0, 6))
        ent_find = ttk.Entry(search_box, textvariable=self.var_guide_search, width=22, style="Modern.TEntry")
        ent_find.pack(side="left", padx=(0, 6))
        ent_find.bind("<Return>", lambda _e: self._search_guide())
        ttk.Button(search_box, text="Highlight", style="Secondary.TButton", command=self._search_guide).pack(side="left")

        # Documentation text panel
        doc_border = ttk.Frame(wrap, style="CardBorder.TFrame", padding=1)
        doc_border.pack(fill="both", expand=True)
        doc_frame = ttk.Frame(doc_border, style="Card.TFrame")
        doc_frame.pack(fill="both", expand=True)

        self.guide_text = tk.Text(
            doc_frame,
            bg="#FFFFFF",
            fg=PALETTE["text"],
            font=self.font_ui,
            wrap="word",
            relief="flat",
            padx=22,
            pady=16,
            spacing1=3,
            spacing2=2,
            spacing3=4,
            cursor="arrow",
        )
        gsb = ttk.Scrollbar(doc_frame, orient="vertical", command=self.guide_text.yview)
        self.guide_text.configure(yscrollcommand=gsb.set)
        self.guide_text.pack(side="left", fill="both", expand=True)
        gsb.pack(side="right", fill="y")

        self._populate_guide()

    def _populate_guide(self):
        t = self.guide_text
        base_fam = self.font_ui[0]
        t.tag_configure("h1", font=(base_fam, 14, "bold"), foreground=PALETTE["header_bg"], spacing1=10, spacing3=6)
        t.tag_configure("h2", font=(base_fam, 11, "bold"), foreground="#0369A1", spacing1=10, spacing3=2, lmargin1=6)
        t.tag_configure("body", font=(base_fam, 10), foreground=PALETTE["text"], lmargin1=18, lmargin2=18, spacing3=5)
        t.tag_configure("code", font=self.font_mono, background="#F1F5F9", foreground="#0F172A")
        t.tag_configure("badge_in", font=(base_fam, 8, "bold"), background="#DCFCE7", foreground="#166534")
        t.tag_configure("badge_val", font=(base_fam, 8, "bold"), background="#E0F2FE", foreground="#0369A1")
        t.tag_configure("badge_out", font=(base_fam, 8, "bold"), background="#FEF3C7", foreground="#92400E")
        t.tag_configure("divider", foreground="#CBD5E1", spacing1=4, spacing3=4)
        t.tag_configure("search_hit", background="#FDE047", foreground="#0F172A")

        def add_sec(key, title):
            self.guide_marks[key] = t.index("end-1c")
            t.mark_set(f"sec_{key}", "end-1c")
            t.mark_gravity(f"sec_{key}", "left")
            if key != "overview":
                t.insert("end", "\n" + "─" * 78 + "\n", "divider")
            t.insert("end", f"{title}\n", "h1")

        def add_item(title, badge_txt, badge_tag, desc_parts):
            t.insert("end", f"▪ {title}   ", "h2")
            t.insert("end", f" {badge_txt} \n", badge_tag)
            for txt, tag in desc_parts:
                t.insert("end", txt, tag or "body")
            t.insert("end", "\n", "body")

        t.configure(state="normal")

        # 1. Overview
        add_sec("overview", "1. Overview — West Rapti Hydromet Preparation for WA+ Labs")
        t.insert(
            "end",
            "This tool converts raw Department of Hydrology and Meteorology (DHM) hydrometeorological files "
            "for the West Rapti River Basin into standardized, analysis-ready CSV tables used by Water Accounting Plus (WA+) labs.\n\n"
            "In a single run it performs four tasks:\n"
            "  1. Reads daily gauge precipitation from an Excel workbook, cleans station headers, sums daily rain into monthly totals, "
            "and drops gauges with sparse coverage.\n"
            "  2. Optionally exports the unaggregated daily gauge precipitation matrix for daily quantile mapping.\n"
            "  3. Reads daily river discharge text files (DFL_*.txt), aggregates flow to monthly mean discharge (m³/s) "
            "and monthly runoff volume (MCM), and isolates the selected basin outlet station.\n"
            "  4. Merges high-precision gauge coordinates from Station_Coordinate.csv and records each gauge's full data period.\n",
            "body",
        )

        # 2. Input Folders & Files
        add_sec("inputs", "2. Input Folders & Files (Browse Controls)")
        add_item(
            "Source Pack Folder (--src)",
            "REQUIRED FOLDER (OR USE EXPLICIT FILES)",
            "badge_in",
            [
                ("Root directory of the West Rapti HydroMetData pack. Typically contains ", None),
                ("Temp_PPT/", "code"),
                (" (rainfall Excel workbooks) and ", None),
                ("DailyDischargeRapti/", "code"),
                (" (discharge text files & coordinate CSV). Clicking ", None),
                ("Auto-Detect", "code"),
                (" searches common local directories using ", None),
                ("find_pack()", "code"),
                (".", None),
            ],
        )
        add_item(
            "Output Folder (--out)",
            "DESTINATION FOLDER",
            "badge_in",
            [
                ("Folder where all generated CSV files will be written (defaults to your current working directory). "
                 "Missing folders are created automatically when you run.", None),
            ],
        )
        add_item(
            "Rainfall Workbook (fname)",
            "INPUT EXCEL (.xlsx)",
            "badge_in",
            [
                ("Default: ", None),
                ("rapti_rain.xlsx", "code"),
                (". Enter a filename located anywhere inside the Source Pack (for example ", None),
                ("OutsideBasin_Rainfall.xlsx", "code"),
                (") OR click ", None),
                ("Browse .xlsx...", "code"),
                (" to pick any Excel workbook directly. Must contain one station metadata sheet and one daily precipitation sheet. "
                 "Click ", None),
                ("Load Sheets", "code"),
                (" to inspect sheet names inside the chosen workbook.", None),
            ],
        )
        add_item(
            "Discharge Input (DFL_*.txt)",
            "INPUT FOLDER OR TEXT FILES",
            "badge_in",
            [
                ("Leave blank to auto-detect the ", None),
                ("DailyDischargeRapti", "code"),
                (" subfolder (or search recursively inside Source Pack). You can also browse to a custom folder or pick one/multiple ", None),
                ("DFL_<station_id>.txt", "code"),
                (" files directly. Each file is parsed line-by-line as ", None),
                ("date, discharge_m3s", "code"),
                (" (supporting formats like dd/Mon/YYYY, YYYY-MM-DD, dd/mm/YYYY; blanks/'-'/'NA' become NaN).", None),
            ],
        )
        add_item(
            "Station Coordinates CSV",
            "OPTIONAL COORDINATE FILE",
            "badge_in",
            [
                ("Leave blank to auto-locate ", None),
                ("Station_Coordinate.csv", "code"),
                (" inside the discharge folder. This DHM coordinate file provides ", None),
                ("ID, River Name, Loaction/Location, Lat, Long", "code"),
                (" with higher coordinate precision than 2-decimal values in published reports.", None),
            ],
        )

        # 3. Values, Parameters & Worksheet Names
        add_sec("params", "3. Values, Thresholds & Worksheet Names")
        add_item(
            "Start Date (--start)",
            "DEFAULT: BLANK (ALL DATES)",
            "badge_val",
            [
                ("Inclusive lower date bound formatted as ", None),
                ("YYYY-MM-DD", "code"),
                (" (e.g. ", None),
                ("2000-01-01", "code"),
                ("). Records earlier than this date are excluded from monthly rainfall and monthly discharge outputs.", None),
            ],
        )
        add_item(
            "End Date (--end)",
            "DEFAULT: BLANK (ALL DATES)",
            "badge_val",
            [
                ("Exclusive upper date bound formatted as ", None),
                ("YYYY-MM-DD", "code"),
                (" (e.g. ", None),
                ("2021-01-01", "code"),
                (" keeps records strictly before 2021-01-01, i.e. through December 2020).", None),
            ],
        )
        add_item(
            "Outlet Station ID (--outlet)",
            f"DEFAULT: {OUTLET_ID}",
            "badge_val",
            [
                ("Numeric DHM gauge ID representing the West Rapti basin outlet (Station ", None),
                ("375", "code"),
                (" = Kusum). Used to extract the single-station series written to ", None),
                ("discharge_outlet.csv", "code"),
                (". If the requested ID is missing from the loaded DFL files, the last available station column is used automatically.", None),
            ],
        )
        add_item(
            "Min Monthly Coverage (min_coverage)",
            "DEFAULT: 0.4 (40%)",
            "badge_val",
            [
                ("Decimal between ", None),
                ("0.0", "code"),
                (" and ", None),
                ("1.0", "code"),
                (". Only rain gauges with valid monthly totals in at least this fraction of months over the selected [start, end) window are retained in ", None),
                ("dhm_stations.csv", "code"),
                (" and ", None),
                ("dhm_precip.csv", "code"),
                (".", None),
            ],
        )
        add_item(
            "Min Valid Days / Month (min_count)",
            "DEFAULT: 15",
            "badge_val",
            [
                ("Minimum number of valid daily precipitation readings required inside a calendar month to compute a monthly sum via ", None),
                ("resample('MS').sum(min_count=15)", "code"),
                (". Months with fewer non-missing days are set to NaN so partial months do not under-estimate rainfall.", None),
            ],
        )
        add_item(
            "Precipitation Sheet Name",
            f"DEFAULT: '{PRECIP_SHEET}'",
            "badge_val",
            [
                ("Worksheet name or keyword (e.g. ", None),
                ("precip", "code"),
                (") in the Excel file containing daily rainfall. Matching is case- and space-insensitive. "
                 "The first column must hold dates; remaining column headers are matched to station names (stripping ", None),
                ("(mm) (sum)", "code"),
                (") or numeric station IDs.", None),
            ],
        )
        add_item(
            "Station Metadata Sheet",
            "DEFAULT: 'station'",
            "badge_val",
            [
                ("Worksheet name or keyword containing gauge metadata columns: ", None),
                ("Name", "code"),
                (", ", None),
                ("Station Index", "code"),
                (", ", None),
                ("Longitude", "code"),
                (", ", None),
                ("Latitude", "code"),
                (", and ", None),
                ("Elevation", "code"),
                (" (common column aliases like ", None),
                ("lon/lat/elev/id", "code"),
                (" are recognized automatically).", None),
            ],
        )
        add_item(
            "Also Export Daily Gauge Rainfall",
            "OPTIONAL CHECKBOX",
            "badge_val",
            [
                ("Runs ", None),
                ("dhm_daily()", "code"),
                (" to write the full unaggregated daily gauge precipitation matrix (date × station ID, in mm/day), used in WA+ labs for daily quantile mapping.", None),
            ],
        )

        # 4. Output CSV Files
        add_sec("outputs", "4. Output CSV Files Explained (Customizable Names)")
        add_item(
            "dhm_stations.csv",
            "OUTPUT CSV",
            "badge_out",
            [
                ("Catalog of retained rain gauges that passed ", None),
                ("Min Monthly Coverage", "code"),
                (". Columns: ", None),
                ("id, lon, lat, elev", "code"),
                (".", None),
            ],
        )
        add_item(
            "dhm_precip.csv",
            "OUTPUT CSV",
            "badge_out",
            [
                ("Monthly total rainfall (mm/month) indexed by month-start ", None),
                ("date", "code"),
                (" (YYYY-MM-01), with one column per retained DHM station ", None),
                ("id", "code"),
                (".", None),
            ],
        )
        add_item(
            "discharge_monthly.csv",
            "OUTPUT CSV",
            "badge_out",
            [
                ("Monthly river discharge table across all loaded DFL gauges. Each station produces two columns: ", None),
                ("<id>_m3s", "code"),
                (" (monthly mean flow in m³/s) and ", None),
                ("<id>_MCM", "code"),
                (" (monthly volume in Million Cubic Meters, computed as ", None),
                ("flow_m3s × days_in_month × 86400 / 1e6", "code"),
                (").", None),
            ],
        )
        add_item(
            "discharge_stations.csv",
            "OUTPUT CSV",
            "badge_out",
            [
                ("Discharge gauge metadata table updated from ", None),
                ("Station_Coordinate.csv", "code"),
                (" (columns: ", None),
                ("id, river, location, lon, lat, elev, area_km2, reliable, source, record", "code"),
                ("). If a file already exists in the output folder, its coordinates are updated while preserving extra columns. "
                 "The ", None),
                ("record", "code"),
                (" column (e.g. 1964–2020) always reflects each station's full available DFL record regardless of start/end filters.", None),
            ],
        )
        add_item(
            "discharge_outlet.csv",
            "OUTPUT CSV",
            "badge_out",
            [
                ("Two-column monthly time series (", None),
                ("flow_m3s", "code"),
                (", ", None),
                ("vol_MCM", "code"),
                (") indexed by month-start date for the chosen ", None),
                ("Outlet Station ID", "code"),
                (".", None),
            ],
        )
        add_item(
            "dhm_daily.csv (Optional)",
            "OPTIONAL OUTPUT CSV",
            "badge_out",
            [
                ("Daily gauge precipitation table (mm/day) indexed by ", None),
                ("date", "code"),
                (" across all matched gauges in the Excel workbook.", None),
            ],
        )

        # 5. Pack Tools
        add_sec("tools", "5. Pack Tools Tab Explained")
        add_item(
            "Scan Folder (find_pack / find_zips)",
            "DISCOVERY TOOL",
            "badge_val",
            [
                ("Searches a chosen folder (such as Downloads or a synced Google Drive folder) for an extracted pack holding ", None),
                ("rapti_rain.xlsx", "code"),
                (" or compressed ", None),
                ("HydroMet*.zip", "code"),
                (" archives.", None),
            ],
        )
        add_item(
            "Install Standard Pack Layout (install_pack)",
            "LAYOUT ORGANIZER",
            "badge_val",
            [
                ("Safely copies ", None),
                ("rapti_rain.xlsx", "code"),
                (", ", None),
                ("OutsideBasin_Rainfall.xlsx", "code"),
                (", ", None),
                ("DFL_*.txt", "code"),
                (", and ", None),
                ("Station_Coordinate.csv", "code"),
                (" from any messy folder into the exact structure WA+ labs expect:\n  • ", None),
                ("<target>/Temp_PPT/rapti_rain.xlsx", "code"),
                ("\n  • ", None),
                ("<target>/Temp_PPT/OutsideBasin_Rainfall.xlsx", "code"),
                ("\n  • ", None),
                ("<target>/DailyDischargeRapti/DFL_<id>.txt", "code"),
            ],
        )

        t.configure(state="disabled")

    def _jump_guide(self, key):
        try:
            self.guide_text.see(f"sec_{key}")
        except tk.TclError:
            pass

    def _search_guide(self):
        t = self.guide_text
        term = self.var_guide_search.get().strip()
        t.tag_remove("search_hit", "1.0", "end")
        if not term:
            return
        idx = "1.0"
        first = None
        while True:
            pos = t.search(term, idx, stopindex="end", nocase=True)
            if not pos:
                break
            end = f"{pos}+{len(term)}c"
            t.tag_add("search_hit", pos, end)
            if first is None:
                first = pos
            idx = end
        if first:
            t.see(first)

    # ---------------- Browse & Inspect Callbacks ----------------
    def _pick_dir(self, var: tk.StringVar):
        init = var.get().strip()
        if not init or not os.path.isdir(init):
            init = os.getcwd()
        d = filedialog.askdirectory(initialdir=init)
        if d:
            var.set(d)

    def _browse_src(self):
        self._pick_dir(self.var_src)
        self._refresh_pack_banner()

    def _browse_out(self):
        self._pick_dir(self.var_out)

    def _open_output_dir(self):
        out = self.var_out.get().strip() or "."
        if not os.path.isdir(out):
            messagebox.showinfo("Output Folder", f"Folder does not exist yet:\n{out}\nIt will be created when you run preparation.")
            return
        self._open_path(out)

    def _open_path(self, path):
        try:
            if platform.system() == "Windows":
                os.startfile(path)
            elif platform.system() == "Darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception as exc:
            messagebox.showerror("Open Error", f"Could not open:\n{path}\n\n{exc}")

    def _browse_rain_xlsx(self):
        init_dir = self.var_src.get().strip()
        if not init_dir or not os.path.isdir(init_dir):
            init_dir = os.getcwd()
        f = filedialog.askopenfilename(
            title="Select DHM Rainfall Excel Workbook",
            initialdir=init_dir,
            filetypes=[("Excel Workbooks", "*.xlsx *.xls"), ("All Files", "*.*")],
        )
        if not f:
            return
        src = self.var_src.get().strip()
        if src and os.path.isdir(src):
            try:
                rel = os.path.relpath(f, src)
                if not rel.startswith("..") and os.path.basename(f).lower() in ("rapti_rain.xlsx", "outsidebasin_rainfall.xlsx"):
                    self.var_rain_file.set(os.path.basename(f))
                else:
                    self.var_rain_file.set(f)
            except ValueError:
                self.var_rain_file.set(f)
        else:
            self.var_rain_file.set(f)
            parent = os.path.dirname(f)
            if os.path.basename(parent).lower() == "temp_ppt":
                self.var_src.set(os.path.dirname(parent))
        self._load_excel_sheets(silent=True)

    def _browse_dsrc_folder(self):
        init = self.var_src.get().strip() or os.getcwd()
        d = filedialog.askdirectory(title="Select Discharge Folder (containing DFL_*.txt)", initialdir=init)
        if d:
            self.var_dsrc.set(d)

    def _browse_dfl_files(self):
        init = self.var_src.get().strip() or os.getcwd()
        files = filedialog.askopenfilenames(
            title="Select DFL_*.txt Discharge Files",
            initialdir=init,
            filetypes=[("DFL Discharge Files", "DFL_*.txt"), ("Text Files", "*.txt"), ("All Files", "*.*")],
        )
        if files:
            self.var_dsrc.set("; ".join(files))

    def _browse_coord_csv(self):
        init = self.var_src.get().strip() or os.getcwd()
        f = filedialog.askopenfilename(
            title="Select Station_Coordinate.csv",
            initialdir=init,
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
        )
        if f:
            self.var_coord_file.set(f)

    def _load_excel_sheets(self, silent=False):
        try:
            xls = _rain_xlsx(self.var_src.get().strip(), self.var_rain_file.get().strip())
            with pd.ExcelFile(xls) as xl:
                names = xl.sheet_names
            self.cb_precip_sheet["values"] = names
            self.cb_station_sheet["values"] = names
            if not silent:
                messagebox.showinfo("Excel Sheets Loaded", f"Workbook: {os.path.basename(xls)}\n\nSheets found:\n• " + "\n• ".join(names))
        except Exception as exc:
            if not silent:
                messagebox.showerror("Sheet Inspection Failed", str(exc))

    def _auto_detect_pack(self):
        candidates = [
            self.var_src.get().strip(),
            os.getcwd(),
            os.path.dirname(os.getcwd()),
            os.path.join(os.path.expanduser("~"), "Desktop"),
            os.path.join(os.path.expanduser("~"), "Documents"),
            os.path.join(os.path.expanduser("~"), "Downloads"),
        ]
        found = find_pack(*candidates, depth=4)
        if found:
            self.var_src.set(found)
            self._refresh_pack_banner()
            self.var_status.set(f"Auto-detected Hydromet pack at: {found}")
        else:
            messagebox.showinfo(
                "Pack Not Found",
                "Could not find rapti_rain.xlsx in current folder, Desktop, Documents, or Downloads.\n\n"
                "Use 'Browse Folder...' or open the 'Pack Tools' tab to scan a specific drive/folder or extract a zip.",
            )

    def _schedule_pack_inspect(self):
        if self._inspect_after_id is not None:
            self.root.after_cancel(self._inspect_after_id)
        self._inspect_after_id = self.root.after(350, self._refresh_pack_banner)

    def _refresh_pack_banner(self):
        self._inspect_after_id = None
        src = self.var_src.get().strip()
        if not src:
            self.var_pack_info.set("Source Folder not selected yet — browse to a pack folder or specify explicit files below.")
            self.pack_banner.configure(bg="#F8FAFC", fg=PALETTE["muted"])
            self.header_badge.configure(text="● Waiting for Source", bg="#1E3A5F", fg="#E0F2FE")
            return
        if not os.path.isdir(src):
            self.var_pack_info.set(f"Folder does not exist: {src}")
            self.pack_banner.configure(bg=PALETTE["err_bg"], fg=PALETTE["err_fg"])
            self.header_badge.configure(text="● Folder Missing", bg="#7F1D1D", fg="#FEE2E2")
            return
        # Avoid blocking on top-level drive roots
        if len(Path(os.path.abspath(src)).parts) <= 1:
            self.var_pack_info.set("Root drive selected — please select the specific HydroMet folder.")
            self.pack_banner.configure(bg=PALETTE["warn_bg"], fg=PALETTE["warn_fg"])
            return

        info = describe_pack(src, depth=4)
        self.var_pack_info.set(f"Pack Inventory:  {info}")
        if "rapti_rain.xlsx: yes" in info and "DFL_*.txt files: 0" not in info:
            self.pack_banner.configure(bg=PALETTE["ok_bg"], fg=PALETTE["ok_fg"])
            self.header_badge.configure(text="● Pack Ready", bg="#14532D", fg="#DCFCE7")
        else:
            self.pack_banner.configure(bg=PALETTE["warn_bg"], fg=PALETTE["warn_fg"])
            self.header_badge.configure(text="● Partial Pack", bg="#78350F", fg="#FEF3C7")

    def _toggle_daily_entry(self):
        if self.entry_out_daily is not None:
            self.entry_out_daily.configure(state="normal" if self.var_export_daily.get() else "disabled")

    def _reset_defaults(self):
        if self.running:
            return
        self.var_rain_file.set("rapti_rain.xlsx")
        self.var_dsrc.set("")
        self.var_coord_file.set("")
        self.var_start.set("")
        self.var_end.set("")
        self.var_outlet.set(str(OUTLET_ID))
        self.var_min_cov.set("0.4")
        self.var_min_count.set("15")
        self.var_precip_sheet.set(PRECIP_SHEET)
        self.var_station_sheet.set("station")
        self.var_export_daily.set(False)

        self.var_out_dhm_stations.set("dhm_stations.csv")
        self.var_out_dhm_precip.set("dhm_precip.csv")
        self.var_out_dis_monthly.set("discharge_monthly.csv")
        self.var_out_dis_stations.set("discharge_stations.csv")
        self.var_out_dis_outlet.set("discharge_outlet.csv")
        self.var_out_dhm_daily.set("dhm_daily.csv")
        self._toggle_daily_entry()
        self.var_status.set("Parameters and filenames reset to defaults.")

    # ---------------- Validation & Execution ----------------
    def _gather_and_validate(self):
        src = self.var_src.get().strip()
        out = self.var_out.get().strip() or "."
        rain_file = self.var_rain_file.get().strip() or "rapti_rain.xlsx"
        dsrc = self.var_dsrc.get().strip()
        coord_file = self.var_coord_file.get().strip()

        start = self.var_start.get().strip() or None
        end = self.var_end.get().strip() or None
        if start:
            try:
                s_ts = pd.Timestamp(start)
            except Exception:
                raise ValueError(f"Invalid Start Date '{start}'. Use YYYY-MM-DD (e.g. 2000-01-01).")
        if end:
            try:
                e_ts = pd.Timestamp(end)
            except Exception:
                raise ValueError(f"Invalid End Date '{end}'. Use YYYY-MM-DD (e.g. 2021-01-01).")
        if start and end and s_ts >= e_ts:
            raise ValueError(f"Start Date ({start}) must be earlier than End Date ({end}).")

        try:
            outlet = int(self.var_outlet.get().strip())
        except ValueError:
            raise ValueError(f"Outlet Station ID must be an integer (got '{self.var_outlet.get()}').")

        try:
            min_cov = float(self.var_min_cov.get().strip())
            if not (0.0 <= min_cov <= 1.0):
                raise ValueError
        except ValueError:
            raise ValueError("Min Monthly Coverage must be a decimal between 0.0 and 1.0 (e.g. 0.4).")

        try:
            min_count = int(self.var_min_count.get().strip())
            if not (1 <= min_count <= 31):
                raise ValueError
        except ValueError:
            raise ValueError("Min Valid Days / Month must be an integer between 1 and 31 (default 15).")

        precip_sheet = self.var_precip_sheet.get()
        if not precip_sheet or not precip_sheet.strip():
            precip_sheet = "precip"
        station_sheet = self.var_station_sheet.get().strip() or "station"

        # Check files are resolvable
        xls_path = _rain_xlsx(src, rain_file)

        if dsrc:
            dfls = _resolve_dfl_files(dsrc)
            if not dfls:
                raise FileNotFoundError(f"No DFL_*.txt files found in: {dsrc}")
            eff_dsrc = dsrc
        else:
            if not src or not os.path.isdir(src):
                raise FileNotFoundError("Please select a valid Source Pack Folder (--src) or browse to DFL_*.txt discharge files.")
            eff_dsrc = next((os.path.join(src, d) for d in os.listdir(src) if d.lower() == "dailydischargerapti"), src)
            dfls = _resolve_dfl_files(eff_dsrc)
            if not dfls:
                raise FileNotFoundError(f"No DFL_*.txt files found under {eff_dsrc}")

        if coord_file and not os.path.isfile(coord_file):
            raise FileNotFoundError(f"Coordinate CSV does not exist: {coord_file}")

        out_names = {
            "dhm_stations": self.var_out_dhm_stations.get().strip() or "dhm_stations.csv",
            "dhm_precip": self.var_out_dhm_precip.get().strip() or "dhm_precip.csv",
            "discharge_monthly": self.var_out_dis_monthly.get().strip() or "discharge_monthly.csv",
            "discharge_stations": self.var_out_dis_stations.get().strip() or "discharge_stations.csv",
            "discharge_outlet": self.var_out_dis_outlet.get().strip() or "discharge_outlet.csv",
            "dhm_daily": self.var_out_dhm_daily.get().strip() or "dhm_daily.csv",
        }

        return {
            "src": src,
            "out": out,
            "start": start,
            "end": end,
            "outlet": outlet,
            "rain_file": rain_file,
            "dsrc_override": dsrc,
            "coord_override": coord_file,
            "min_coverage": min_cov,
            "min_count": min_count,
            "station_sheet": station_sheet,
            "precip_sheet": precip_sheet,
            "export_daily": self.var_export_daily.get(),
            "out_names": out_names,
            "_diag": (xls_path, len(dfls)),
        }

    def _validate_action(self):
        try:
            cfg = self._gather_and_validate()
            xls_path, dfl_count = cfg["_diag"]
            messagebox.showinfo(
                "Inputs Valid",
                "All inputs and parameters are valid!\n\n"
                f"• Rainfall workbook: {xls_path}\n"
                f"• Discharge files found: {dfl_count} DFL_*.txt file(s)\n"
                f"• Outlet station ID: {cfg['outlet']}\n"
                f"• Output folder: {os.path.abspath(cfg['out'])}",
            )
        except Exception as exc:
            messagebox.showerror("Validation Error", str(exc))

    def _start_run(self):
        if self.running:
            return
        try:
            cfg = self._gather_and_validate()
        except Exception as exc:
            messagebox.showerror("Invalid Configuration", str(exc))
            return
        cfg.pop("_diag", None)

        self.running = True
        self.btn_run.configure(state="disabled")
        self.progress["value"] = 0
        self.var_status.set("Starting preparation...")
        self.header_badge.configure(text="● Processing...", bg="#1D4ED8", fg="#DBEAFE")
        self.nb.select(self.tab_output)
        self._append_log("─" * 64, "info")
        self._append_log(f"Started run -> Output folder: {os.path.abspath(cfg['out'])}", "info")

        def worker():
            t0 = time.time()
            try:
                res = run_pipeline(
                    **cfg,
                    log_fn=lambda m: self.msg_queue.put(("log", m)),
                    progress_fn=lambda p, txt: self.msg_queue.put(("prog", (p, txt))),
                )
                elapsed = time.time() - t0
                res["elapsed"] = elapsed
                self.msg_queue.put(("done", res))
            except ImportError as exc:
                self.msg_queue.put(("err", f"Missing dependency: {exc}. If reading .xlsx, install openpyxl (pip install openpyxl)."))
            except Exception as exc:
                self.msg_queue.put(("err", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.msg_queue.get_nowait()
                if kind == "log":
                    tag = "warn" if payload.startswith(("WARNING", "NOTE")) else None
                    self._append_log(payload, tag)
                elif kind == "prog":
                    pct, txt = payload
                    self.progress["value"] = pct
                    self.var_status.set(txt)
                elif kind == "done":
                    self._on_run_done(payload)
                elif kind == "err":
                    self._on_run_error(payload)
        except queue.Empty:
            pass
        self.root.after(80, self._poll_queue)

    def _on_run_done(self, res):
        self.running = False
        self.btn_run.configure(state="normal")
        self.progress["value"] = 100
        self.var_status.set(f"Done in {res['elapsed']:.2f}s — saved {len(res['generated_files'])} CSV files.")
        self.header_badge.configure(text="● Completed", bg="#14532D", fg="#DCFCE7")
        self._append_log(f"Completed in {res['elapsed']:.2f}s.", "ok")

        self.metric_vars["rain_gauges"].set(str(res["rain_gauges"]))
        self.metric_vars["rain_months"].set(str(res["rain_months"]))
        self.metric_vars["dis_gauges"].set(str(res["discharge_gauges"]))
        self.metric_vars["outlet"].set(str(res["outlet"]))

        self.preview_files = {os.path.basename(p): p for p in res["generated_files"] if os.path.isfile(p)}
        names = list(self.preview_files.keys())
        self.cb_preview["values"] = names
        if names:
            self.var_preview_choice.set(names[0])
            self._load_preview_csv()

    def _on_run_error(self, msg):
        self.running = False
        self.btn_run.configure(state="normal")
        self.progress["value"] = 0
        self.var_status.set("Error during processing — check Console Log.")
        self.header_badge.configure(text="● Error", bg="#7F1D1D", fg="#FEE2E2")
        self._append_log(f"ERROR: {msg}", "err")
        messagebox.showerror("Processing Failed", msg)

    # ---------------- Console Log & Table Preview ----------------
    def _append_log(self, msg, tag=None):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", msg + "\n", tag)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _load_preview_csv(self):
        name = self.var_preview_choice.get()
        path = self.preview_files.get(name)
        if not path or not os.path.isfile(path):
            return
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            messagebox.showerror("Preview Error", f"Could not read {name}:\n{exc}")
            return

        total_rows, total_cols = df.shape
        max_rows = 250
        df_show = df.head(max_rows)
        self.var_preview_meta.set(
            f"Showing {len(df_show)} of {total_rows} rows × {total_cols} columns"
        )

        tree = self.preview_tree
        tree.delete(*tree.get_children())
        cols = [str(c) for c in df_show.columns]
        tree["columns"] = cols

        for c in cols:
            tree.heading(c, text=c)
            sample_lens = [len(str(v)) for v in df_show[c].head(20).tolist()]
            max_len = max([len(c)] + sample_lens)
            col_w = max(85, min(190, max_len * 8 + 20))
            tree.column(c, width=col_w, minwidth=65, stretch=False, anchor="w")

        for idx, row in enumerate(df_show.itertuples(index=False, name=None)):
            vals = ["" if pd.isna(v) else (f"{v:.4g}" if isinstance(v, float) else str(v)) for v in row]
            tree.insert("", "end", values=vals, tags=("odd" if idx % 2 else "even",))

    def _open_selected_csv(self):
        name = self.var_preview_choice.get()
        path = self.preview_files.get(name)
        if path and os.path.isfile(path):
            self._open_path(path)
        else:
            messagebox.showinfo("No File", "Run preparation first to preview or open a generated CSV.")

    # ---------------- Pack Tools Callbacks ----------------
    def _browse_scan_base(self):
        self._pick_dir(self.var_scan_base)

    def _run_scan_tools(self):
        base = self.var_scan_base.get().strip()
        if not base or not os.path.isdir(base):
            messagebox.showerror("Invalid Folder", "Please select a valid folder to scan.")
            return
        pack = find_pack(base, depth=5)
        zips = find_zips(base, depth=3)
        self._last_found_pack = pack or ""
        if zips and not self.var_zip_path.get().strip():
            self.var_zip_path.set(zips[0])

        lines = [f"Scanned: {base}", ""]
        lines.append(f"Detected Pack Root : {pack if pack else 'None found'}")
        if pack:
            lines.append(f"Inventory          : {describe_pack(pack)}")
        lines.append("")
        lines.append(f"HydroMet Zips Found ({len(zips)}):")
        if zips:
            lines.extend(f"  • {z}" for z in zips)
        else:
            lines.append("  (none)")

        self.scan_result_text.configure(state="normal")
        self.scan_result_text.delete("1.0", "end")
        self.scan_result_text.insert("1.0", "\n".join(lines))
        self.scan_result_text.configure(state="disabled")

    def _apply_found_pack(self):
        if not self._last_found_pack:
            messagebox.showinfo("No Pack Detected", "Run 'Scan Folder' first to detect a pack.")
            return
        self.var_src.set(self._last_found_pack)
        self._refresh_pack_banner()
        self.nb.select(self.tab_config)

    def _browse_zip_file(self):
        init = self.var_scan_base.get().strip() or os.getcwd()
        f = filedialog.askopenfilename(
            title="Select HydroMet Zip Archive",
            initialdir=init,
            filetypes=[("Zip Archives", "*.zip"), ("All Files", "*.*")],
        )
        if f:
            self.var_zip_path.set(f)

    def _extract_zip_pack(self):
        zp = self.var_zip_path.get().strip()
        if not zp or not os.path.isfile(zp):
            messagebox.showerror("Missing Zip", "Please browse to a valid .zip file first.")
            return
        dst = filedialog.askdirectory(title="Select Folder to Extract Into", initialdir=os.path.dirname(zp))
        if not dst:
            return
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(dst)
            pack = find_pack(dst, depth=5) or dst
            self.var_src.set(pack)
            self._refresh_pack_banner()
            messagebox.showinfo("Extracted", f"Archive extracted to:\n{dst}\n\nSource Pack set to:\n{pack}")
            self.nb.select(self.tab_config)
        except Exception as exc:
            messagebox.showerror("Extraction Error", str(exc))

    def _run_install_pack(self):
        src = self.var_install_src.get().strip()
        dst = self.var_install_dst.get().strip()
        if not src or not os.path.isdir(src):
            messagebox.showerror("Invalid Raw Source", "Choose an existing Raw Source Folder.")
            return
        if not dst:
            messagebox.showerror("Invalid Target", "Choose a Target Standard Folder.")
            return
        try:
            n = install_pack(src, dst)
            inv = describe_pack(dst)
            messagebox.showinfo("Pack Installed", f"Copied {n} file(s) into standard layout:\n{dst}\n\n{inv}")
        except Exception as exc:
            messagebox.showerror("Install Error", str(exc))

    def _use_installed_as_src(self):
        dst = self.var_install_dst.get().strip()
        if not dst or not os.path.isdir(dst):
            messagebox.showinfo("Target Folder Missing", "Select or install a Target Standard Folder first.")
            return
        self.var_src.set(dst)
        self._refresh_pack_banner()
        self.nb.select(self.tab_config)

    def _on_close(self):
        self.root.destroy()


def launch_gui(initial_src="", initial_out="."):
    root = tk.Tk()
    WestRaptiApp(root, initial_src=initial_src, initial_out=initial_out)
    root.mainloop()


if __name__ == "__main__":
    if len(sys.argv) > 1 and "--gui" not in sys.argv:
        main()
    else:
        launch_gui()