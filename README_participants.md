# WA+ water accounting — participant guide

Four notebooks produce the Water Accounting Plus (WA+) accounts of a river basin, worked on the West Rapti at Kusum:

| Order | Notebook | What it does | Time* |
|---|---|---|---|
| 1 | **Lab1_delineate_interactive** | outlet, basin, DEM and the 300 m WA+ grid | 15–20 min |
| 2 | **Run_B_Data** | rainfall (corrected with the DHM gauges), ET (MODIS vs WaPOR compared), leaf area, biomass, land use | 45–90 min |
| 3 | **Run_C_Accounts** | soil-water model calibrated on the river gauge, WA+ Sheets 1–4 (annual and wet/dry season), ET by land use, water availability and scenarios | 20–40 min |
| 4 | **Run_D_Report** | writes the report (`WA_report.docx` + `.md`) from the Run C results, with your interpretation | 1 min |

\*Colab free tier; Earth Engine downloads vary with server load.

## 1 · Before the workshop
1. A **Google account** with about **5 GB free** in Google Drive.
2. An **Earth Engine Cloud project** (free for non-commercial use): https://code.earthengine.google.com/register → *Use with a Cloud Project* → *Unpaid usage* → your organisation type → create a project → **note the project ID**.
3. Use the **same Google account** for Colab, Drive and Earth Engine. Chrome or Edge, pop-ups allowed.

## 2 · Install (once, ~5 minutes) — nothing to download or unzip
1. Open the **00_Setup** link you received → **File › Save a copy in Drive**.
2. In cell ①, type your **Earth Engine project ID** and your name.
3. **Runtime › Run all**; approve the sign-in windows (Drive, then Earth Engine).
4. Every step must end with ✅. Your notebooks are now in **My Drive › west_rapti**.

## 3 · Running the notebooks
Open a notebook in **My Drive › west_rapti** (double-click → *Open with Google Colaboratory*) → **Runtime › Run all**. Run them in order: **Lab 1 → Run_B_Data → Run_C_Accounts → Run_D_Report**. Each saves to `west_rapti/outputs/`; the next one reads from there.

- **`TEACHING`** (first code cell of Run B and Run C): `False` = results only; `True` = also the maps, sliders and explainer figures. Results are the same.
- **CONFIG cells** hold every setting (period, ET source, gauges, model parameters, transfers, seasons, scenarios). Each line explains its value.
- **The run summary** (last cell of Run C) prints the key numbers and the plausibility checks.
- **The report** (Run D): type your interpretation per section in `NOTES` (or leave it empty and fill the orange lines in Word). It is saved as `WA_report.docx` in the case folder and downloaded to your computer.

## 4 · Another basin
Use a new case folder so the West Rapti results are kept: set `CASE_DIR = 'outputs_<basin>'` in the first code cell of **all four** notebooks, set the outlet (`GAUGE_LON, GAUGE_LAT`) and search box (`BBOX`, `UTM`) in Lab 1, and give your own rain gauges (`GAUGE_SOURCE = 'csv'` with `dhm_stations.csv` + `dhm_precip.csv` in that folder) and river gauge in Run B / Run C.

| You changed | Re-run |
|---|---|
| Outlet, basin source, DEM source, grid | Lab 1 → Run B → Run C → Run D |
| Period, ET source, rain gauges, land-cover settings | Run B → Run C → Run D |
| Model parameters, `TRANSFERS`, `SEASONS`, efficiency, scenarios | Run C → Run D |
| Report title or interpretation | Run D only |

## Troubleshooting
| Message | Fix |
|---|---|
| `No Earth Engine project set` | Run **00_Setup** (cell ①), then re-run the notebook. |
| `… is an OLD waplus.py` | Run **00_Setup** again, then **Runtime › Restart session** and **Run all**. |
| Earth Engine `permission denied` / `not registered` | Finish step 1.2; check the project ID spelling in 00_Setup. |
| `User memory limit exceeded`, tile/download errors | In CONFIG lower `DL_TILE_MB` (8 or 4) and re-run that cell. |
| Colab disconnected / runtime restarted | **Runtime › Run all** again — finished downloads are reused. |
| `wa_sheets_summary.json not found` (Run D) | Run C did not finish, or `CASE_DIR` differs — use the same value as in Run C. |
| `FileNotFoundError` for a `.nc` / `.json` input | The previous notebook did not finish — run it to the end. |
| Land cover export not found | Wait until `landcover_30m.tif` appears in **My Drive › west_rapti**; it goes to the Drive of the account signed in to Earth Engine. |
| No irrigated cropland (class 8) | Run the 🔎 diagnostic cell after the land-use map (with `TEACHING = True`) and send its four lines to your instructor. |
| The outlet is downstream of the river gauge | Fine: the model is calibrated on the gauge's own sub-basin; the rest is reported as model-only. |
| A gauge's area differs > 10 % from DHM | Check its coordinates in `discharge_stations.csv` or lower `MG_ACC_MIN`. |
| An updated notebook was released | Delete that notebook from My Drive › west_rapti and run 00_Setup again (it never overwrites your notebooks). |

Still stuck? Send your instructor a screenshot of the **whole** error cell.
