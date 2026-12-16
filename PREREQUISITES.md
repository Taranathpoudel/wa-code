# WA+ water accounting — prerequisites

## Accounts
| Need | Detail |
|---|---|
| Google account | ≥ 5 GB free in Google Drive. The **same** account for Colab, Drive and Earth Engine. |
| Earth Engine Cloud project | https://code.earthengine.google.com/register → *Use with a Cloud Project* → *Unpaid usage* (government / academic / non-profit) → note the **project ID**. |
| Browser | Chrome or Edge, pop-ups allowed for colab.research.google.com. |

Nothing to install on your laptop: everything runs in Google Colab.

## Skills
Basic hydrology and water balance; GIS basics (CRS, raster, vector). No Python needed: editing a CONFIG value is the only coding.

## Data
| Data | Used by | Where it comes from |
|---|---|---|
| DHM HydroMetData: 11 rain gauges in + 4 outside the basin, station temperatures, daily discharge at 330 Nayagaon (2000–2019), 350 Bagasoti, 360 Jalkundi (2000–2023), 375 Kusum (2003–2023) | Run B, Run C | included (folder `HydroMetData/`) |
| `discharge_stations.csv` — DHM river gauges with coordinates, published areas and record years | Run C (several gauges) | included |
| Satellite data: HydroSHEDS DEM, CHIRPS, MODIS ET / LAI / GPP, WaPOR, ESA WorldCover, Sentinel-1/2, ERA5-Land temperature, SoilGrids | all | downloaded by the notebooks from Earth Engine |

Discharge records end in December 2023, so with the default period 2021–2024 the gauge comparisons use 2021–2023.

## Notebooks
| Notebook | Needs first | Main outputs (in `west_rapti/outputs/`) |
|---|---|---|
| **00_Setup** | the accounts above | engine and notebooks in My Drive › west_rapti, gauge files |
| **Lab 1** · delineate & grid | 00_Setup | `dem_utm.tif`, `basin_mask.nc`, `gridspec.json` |
| **Run_B_Data** | Lab 1 | `P_corrected.nc`, `ET.nc`, `LAI.nc`, `NDM.nc`, `lu.nc`, `et_compare.csv` |
| **Run_C_Accounts** | Run B | `Q_routed.csv`, `wa_sheets_summary.json`, sheet figures, `wa_et_by_landuse.csv`, `wa_seasonal_accounts.csv`, availability statement |

## Settings you may change
Lab 1: outlet `GAUGE_LON, GAUGE_LAT`, `ACC_MIN`, `DOMAIN_SOURCE`, `DEM_SOURCE` · Run B: period `START/END`, `ET_SOURCE`, `ET_COMPARE`, `GAUGE_SOURCE`, `PRECIP_BC`, `LC_SOURCE`, `IRRIG_SOURCE` · Run C: `CF`, `AWC_SOURCE`, gauge `GAUGE_LON, GAUGE_LAT`, `MULTI_GAUGE`, `TRANSFERS`, `IRR_EFFICIENCY`, `SEASONS`, e-flow fractions, `SCENARIOS` · all three: `CASE_DIR`.
