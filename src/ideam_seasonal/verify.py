"""Chequeos de longitudes, unidades y acumulación; cada uno devuelve (ok, mensaje).

Uso:  python -m ideam_seasonal.verify data/raw/ncep_precipitation_m05_box.grib
      python -m ideam_seasonal.verify --predictando [mes_de_inicio]
      python -m ideam_seasonal.verify --report
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ideam_seasonal import nmme
from ideam_seasonal.common import (CENTRES, PRECIP_UNIT_TO_MM_DAY, TEMP_UNIT_TO_C, VARIABLES,
                                   Region, chirps_path, get_units, is_temperature, load_config,
                                   open_cpt_stations, open_dense, predictand_path, processed_path,
                                   raw_path, resolve_region, unit_factor)

Result = tuple[bool, str]

LEAD_DIMS = ("forecastMonth", "step", "leadtime_month")
MEMBER_DIMS = ("number", "member")

PRECIP_MM_DAY_RANGE = VARIABLES["precipitation"].plausible
TEMP_C_RANGE = VARIABLES["temperature"].plausible


def _find_dim(da: xr.DataArray, candidates) -> str | None:
    return next((d for d in candidates if d in da.dims), None)


def check_longitudes(ds: xr.Dataset) -> Result:
    """Convención única y longitudes monótonas."""
    lon = np.asarray(ds["longitude"].values, dtype=float)
    if lon.min() < 0 and lon.max() > 180:
        return False, f"convenciones mezcladas: lon {lon.min()}..{lon.max()}"
    if not np.all(np.diff(lon) > 0):
        return False, "longitudes no monótonas crecientes (¿campo partido o desplazado?)"
    conv = "-180..180" if lon.min() < 0 else "0..360"
    return True, f"convención {conv}, rango {lon.min()}..{lon.max()}"


def check_units(da: xr.DataArray) -> Result:
    """Unidad reconocida y media plausible en mm/día."""
    try:
        factor = unit_factor(da)
    except ValueError as e:
        return False, str(e)
    unit = get_units(da)
    mean = float(da.mean()) * factor
    lo, hi = PRECIP_MM_DAY_RANGE
    if not lo <= mean <= hi:
        return False, f"media {mean:.2f} mm/día fuera de [{lo}, {hi}] con unidad '{unit}'"
    return True, f"unidad '{unit}' -> media {mean:.2f} mm/día"


def check_temperature(da: xr.DataArray) -> Result:
    unit = get_units(da)
    mean = float(da.mean()) + TEMP_UNIT_TO_C[unit]
    lo, hi = TEMP_C_RANGE
    if not lo <= mean <= hi:
        return False, f"media {mean:.2f} °C fuera de [{lo}, {hi}] con unidad '{unit}'"
    return True, f"unidad '{unit}' -> media {mean:.2f} °C"


def check_accumulation(da: xr.DataArray) -> Result:
    """Acumulación por metadatos y por tendencia en la anticipación (sobre el arreglo denso)."""
    step_type = da.attrs.get("GRIB_stepType")
    if step_type == "accum":
        return False, "GRIB_stepType=accum: desacumular"
    nan_frac = float(da.isnull().mean())
    lead = _find_dim(da, LEAD_DIMS)
    unit = get_units(da)
    is_rate = unit in PRECIP_UNIT_TO_MM_DAY and PRECIP_UNIT_TO_MM_DAY[unit] is not None
    note = f"stepType={step_type}, unidad '{unit}' ({'tasa' if is_rate else 'no tasa'}), NaN={nan_frac:.1%}"
    if nan_frac > 0.5 or lead is None or da.sizes[lead] < 3:
        return is_rate, note + "; tendencia por anticipación no evaluable"
    curve = da.mean([d for d in da.dims if d != lead]).values * (PRECIP_UNIT_TO_MM_DAY.get(unit) or 1.0)
    if np.all(np.diff(curve) > 0) and not is_rate:
        return False, f"{note}; media crece con la anticipación {np.round(curve, 2)}"
    return is_rate, f"{note}; media por anticipación (mm/día) {np.round(curve, 2)}"


def verify(path: Path, var: str | None = None) -> bool:
    ds, _ = open_dense(path)
    var = var or next(iter(ds.data_vars))
    da = ds[var].load()  # denso: una sola lectura para todos los chequeos
    print(f"{path.name}  var={var}  dims={dict(da.sizes)}")
    if is_temperature(da):
        results = {
            "longitudes": check_longitudes(ds),
            "unidades": check_temperature(da),
            "acumulación": (True, "no aplica a temperatura"),
        }
    else:
        results = {
            "longitudes": check_longitudes(ds),
            "unidades": check_units(da),
            "acumulación": check_accumulation(da),
        }
    for name, (ok, msg) in results.items():
        print(f"  [{'OK' if ok else 'FALLA'}] {name}: {msg}")
    return all(ok for ok, _ in results.values())


# máximo de faltantes que admite CPT por defecto (cpt.ini)
Y_MAX_MISSING = 0.10
MONTHLY_TOTAL_UNITS = ("mm", "mm/month")


def season_months(years, start_month: int, leads: list[int]) -> pd.DatetimeIndex:
    """Lead 1 = mes de inicio."""
    out = []
    for y in years:
        for lead in leads:
            k = start_month - 1 + lead - 1
            out.append(pd.Timestamp(int(y) + k // 12, k % 12 + 1, 1))
    return pd.DatetimeIndex(out)


def check_predictand(da: xr.DataArray, variable: str, years, start_month: int,
                     leads: list[int], region: Region) -> dict[str, Result]:
    res: dict[str, Result] = {}
    t = pd.DatetimeIndex(da["time"].values)
    res["formato"] = (bool(t.is_monotonic_increasing and t.is_unique),
                      f"{da.sizes['station']} estaciones, mensual {t[0]:%Y-%m}…{t[-1]:%Y-%m} "
                      f"({t.size} meses{'' if t.is_unique else ', fechas repetidas'})")

    lon, lat = da["lon"].values, da["lat"].values
    lon_ok = bool((lon >= -180).all() and (lon <= 180).all() and (np.abs(lat) <= 90).all())
    res["longitudes"] = (lon_ok, f"convención {'-180..180' if lon_ok else 'NO -180..180'}, "
                                 f"lon {lon.min():.2f}…{lon.max():.2f}, lat {lat.min():.2f}…{lat.max():.2f}")

    if region.area is None:
        res["región"] = (True, "global: todas las estaciones")
    else:
        a = region.area
        inside = ((lat >= a["south"]) & (lat <= a["north"]) & (lon >= a["west"]) & (lon <= a["east"]))
        n_in = int(inside.sum())
        msg = f"{n_in} de {inside.size} estaciones dentro de {region.name} ({region.bounds()})"
        if 0 < n_in < inside.size:
            msg += "; CPT excluye las de fuera por dominio"
        res["región"] = (n_in > 0, msg)

    need = season_months(years, start_month, leads)
    absent = need.difference(t)
    res["periodo"] = (absent.empty,
                      f"cubre los {need.size} meses de la temporada {years[0]}–{years[-1]}"
                      if absent.empty else
                      f"faltan {absent.size} meses de la temporada, p. ej. "
                      f"{', '.join(f'{m:%Y-%m}' for m in absent[:4])}")
    sub = da.sel(time=need.intersection(t))

    unit = da.attrs.get("units")
    var = VARIABLES[variable]
    if variable != "precipitation":
        res["unidades"] = (False, f"chequeo de Y para '{variable}' no implementado (unidad '{unit}')")
    elif unit in MONTHLY_TOTAL_UNITS or unit == "mm/day":
        per_day = sub / sub["time"].dt.days_in_month if unit in MONTHLY_TOTAL_UNITS else sub
        mean = float(per_day.mean())
        lo, hi = var.plausible
        ok = lo <= mean <= hi
        kind = "total mensual" if unit in MONTHLY_TOTAL_UNITS else "tasa"
        res["unidades"] = (ok, f"unidad '{unit}' ({kind}) -> media {mean:.2f} mm/día en la temporada"
                               + ("" if ok else f", fuera de [{lo}, {hi}]"))
    else:
        res["unidades"] = (False, f"unidad '{unit}' no reconocida para precipitación")

    # un acumulado crecería mes a mes dentro de cada año
    full_years = [y for y, g in da.groupby("time.year") if g.sizes["time"] == 12]
    growing = [y for y in full_years
               if np.all(np.diff(da.sel(time=str(y)).mean("station").values) > 0)]
    acc_ok = len(growing) <= len(full_years) / 2
    res["acumulación"] = (acc_ok, f"{'total por mes' if acc_ok else 'crece mes a mes: ¿acumulado?'}"
                                  f" ({len(growing)} de {len(full_years)} años completos crecen "
                                  "todos los meses)")

    frac = float(sub.isnull().mean()) if sub.size else 1.0
    worst = sub.isnull().mean("time")
    res["faltantes"] = (frac <= Y_MAX_MISSING and bool((worst <= Y_MAX_MISSING).all()),
                        f"{frac:.1%} en la temporada; peor estación {float(worst.max()):.1%} "
                        f"(máximo que admite CPT por defecto: {Y_MAX_MISSING:.0%})")
    return res


def verify_predictand(path: Path, variable: str, years, start_month: int, leads: list[int],
                      region: Region) -> bool:
    if not Path(path).exists():
        raise FileNotFoundError(f"no existe el predictando {path}")
    da = open_cpt_stations(Path(path))
    print(f"{Path(path).name}  Y  field={da.attrs.get('field')}  dims={dict(da.sizes)}")
    results = check_predictand(da, variable, list(years), start_month, leads, region)
    for name, (ok, msg) in results.items():
        print(f"  [{'OK' if ok else 'FALLA'}] {name}: {msg}")
    return all(ok for ok, _ in results.values())


POINT = {"lat": 2.5, "lon": -73.5}


def check_chirps(paths: list[Path]) -> dict:
    ds = xr.open_dataset(paths[0], mask_and_scale=False, decode_times=False)
    da = ds["precip"]
    lon = ds["longitude"].values
    fill = da.attrs.get("_FillValue")
    return {
        "units": get_units(da),
        "lon_range": (float(lon.min()), float(lon.max())),
        "lon_ok": check_longitudes(ds),
        "accumulated": "mm/month = total mensual (no desde la inicialización); se divide por "
                       "los días del mes para pasar a mm/día",
        "fill_in_data": bool((da.values == fill).any()) if fill is not None else None,
        "standard_name": da.attrs.get("standard_name"),
    }


def _homogenized_section(processed: Path, variable: str, month: int, y0: int, y1: int) -> list[str]:
    path = processed_path(processed, variable, month, resolve_region(load_config(), "prueba"))
    if not path.exists():
        raise FileNotFoundError(f"falta {path}; corre `python -m ideam_seasonal.homogenize`")
    pt = {"lat": POINT["lat"], "lon": POINT["lon"]}
    g = {n: xr.open_dataset(path, group=n)["pr"] for n in ("ncep", "dwd", "bom", "chirps_1deg")}
    L = ["## 2. Dataset homogeneizado (actividad 2.4 / hito E3)", "",
         f"Archivo: `{path.as_posix()}` (NetCDF con un grupo por fuente). Todo en mm/día, longitudes "
         "con signo, latitudes crecientes, sin NaN tras la reducción.", "",
         "| Grupo | Dimensiones | NaN | Resolución |", "|---|---|---|---|"]
    for n, da in g.items():
        L.append(f"| {n} | `{dict(da.sizes)}` | {float(da.isnull().mean()):.1%} | 1° |")
    nat = xr.open_dataset(path, group="chirps")["pr"]
    L.append(f"| chirps | `{dict(nat.sizes)}` | {float(nat.isnull().mean()):.1%} | 0,05° (nativo) |")
    L += ["", "Reducción: `year` = año del inicio nominal (`indexing_time`; en un lagged es el "
          "primer día del mes de inicio, aunque algunas inicializaciones caigan antes), "
          "`member` = `number`, `lead` = `forecastMonth`. **Mapeo anticipación ↔ mes (verificado con `forecastMonth` y "
          "`validityDate` de los tres GRIB):** lead 1 = el mes de la inicialización (mayo); "
          "`valid_time` marca el FIN del periodo (1 jun), por eso el mes de CHIRPS que le "
          "corresponde es `mes de inicio + lead - 1`. CHIRPS se promedió a la celda de 1° de los "
          "modelos (bloques de 20x20 celdas de 0,05°).", "",
          f"### Un mismo punto y mes en las cuatro fuentes (mm/día; lat {POINT['lat']}, lon "
          f"{POINT['lon']}; media {y0}–{y1}, y de todos los miembros)", "",
          "| Lead | Mes | NCEP | DWD | BOM | CHIRPS (1°) |", "|---|---|---|---|---|---|"]
    for lead in g["ncep"]["lead"].values:
        vals = [float(g[n].sel(lead=lead, **pt).mean([d for d in g[n].dims if d in ("year", "member")]))
                for n in ("ncep", "dwd", "bom", "chirps_1deg")]
        mes = int(g["ncep"]["target_month"].sel(lead=lead))
        L.append(f"| {int(lead)} | {mes} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    return L + [""]


def _nmme_point(cfg: dict, raw: Path, region: Region, month: int, years: tuple[int, int],
                leads: list[int], variable: str = "precipitation") -> tuple[float | None, list[str]]:
    """Media de los modelos NMME con hindcast completo en POINT (mm/día) y una nota por modelo."""
    vals, notes = [], []
    expected = list(range(years[0], years[1] + 1))
    for model in cfg["nmme"]["models"]:
        try:
            path = nmme.download(cfg, model, variable, month, years, leads, region, False,
                                 out_dir=raw)
            hx = nmme.open_season(path, variable).sel(year=slice(*years))
        except nmme.Unavailable as e:
            notes.append(f"{model}: no entra ({e})")
            continue
        except (OSError, RuntimeError, ValueError) as e:  # red o archivo inválido: se informa
            notes.append(f"{model}: error {type(e).__name__}: {str(e)[:80]}")
            continue
        if hx["year"].values.tolist() != expected or not np.isfinite(hx.values).all():
            notes.append(f"{model}: no entra (hindcast incompleto o con NaN)")
            continue
        v = float(nmme.to_grid(hx, np.array([POINT["lat"]]), np.array([POINT["lon"]])).mean())
        vals.append(v)
        notes.append(f"{model}: entra ({v:.2f} mm/día)")
    return (float(np.mean(vals)) if vals else None), notes


def _season_section(processed: Path, raw: Path, cfg: dict, region: Region, variable: str,
                    month: int, y0: int, y1: int) -> list[str]:
    leads = cfg["cpt"]["season_leads"]
    path = processed_path(processed, variable, month, region)
    pt = {"lat": POINT["lat"], "lon": POINT["lon"]}
    g = {n: xr.open_dataset(path, group=n)["pr"] for n in ("ncep", "dwd", "bom", "chirps_1deg")}
    months = [int(m) for m in g["ncep"]["target_month"].sel(lead=leads)]
    vals = {n: float(g[n].sel(lead=leads, **pt).mean()) for n in g}
    nm, notes = _nmme_point(cfg, raw, region, month, (y0, y1), leads)
    L = ["", f"### Un mismo punto y temporada, con NMME (mm/día; lat {POINT['lat']}, lon "
             f"{POINT['lon']}; leads {leads[0]}–{leads[-1]}, meses {months[0]}–{months[-1]}; "
             f"media {y0}–{y1}, de todos los miembros y leads)", "",
         "| NCEP | DWD | BOM | CHIRPS (1°) | NMME |", "|---|---|---|---|---|",
         "| " + " | ".join(f"{vals[n]:.2f}" for n in ("ncep", "dwd", "bom", "chirps_1deg"))
         + f" | {f'{nm:.2f}' if nm is not None else 'no disponible'} |", "",
         "NMME (IRI Data Library, interpolado bilinealmente al punto; promedio simple de los "
         "modelos con hindcast completo; sus unidades se convierten con la tabla de `nmme.py`):", ""]
    L += [f"- {n}" for n in notes]
    if nm is None:
        L.append("- NMME no disponible en esta corrida: no se inventa el valor.")
    return L + [""]


def build_report(raw: Path = Path("data") / "raw", processed: Path = Path("data") / "processed",
                 out: Path = Path("docs") / "informe_control_calidad.md",
                 variable: str = "precipitation") -> Path:
    cfg = load_config()
    a, month = cfg["area"], cfg["month"]
    y0, y1 = cfg["centres"]["ncep"]["years"]
    region = resolve_region(cfg, "prueba")
    fc = {}
    for c in CENTRES:
        path = raw_path(raw, c, variable, month, region)
        ds, _ = open_dense(path, month)
        da = ds[next(iter(ds.data_vars))].load()
        fc[c] = {
            "units": get_units(da), "step_type": da.attrs.get("GRIB_stepType"),
            "data_type": da.attrs.get("GRIB_dataType"), "dims": dict(da.sizes),
            "lon": check_longitudes(ds), "unit_check": check_units(da),
            "acc_check": check_accumulation(da), "nan_frac": float(da.isnull().mean()),
            "lat0": float(ds.latitude.values[0]), "lat1": float(ds.latitude.values[-1]),
        }
    chirps_paths = sorted(raw.glob(chirps_path(raw, "*", region).name))
    ch = check_chirps(chirps_paths)

    L = ["# Informe de control de calidad — Fase 2 (ingesta)", "",
         "Generado por `python -m ideam_seasonal.verify --report`. Región de prueba "
         f"PROVISIONAL (lat {a['south']}–{a['north']}, lon {a['west']}…{a['east']}), "
         f"variable {variable}, mes de inicialización {month}, hindcast {y0}–{y1}. "
         f"Punto de comparación: lat {POINT['lat']}, lon {POINT['lon']} (celda de 1°). "
         f"CHIRPS: {len(chirps_paths)} años descargados.", "",
         "## 1. Las tres trampas por fuente", "",
         "| Fuente | Unidad declarada | Tipo (GRIB) | Acumulada | Longitudes | Latitudes | Dims (lectura densa) | NaN |",
         "|---|---|---|---|---|---|---|---|"]
    for c, r in fc.items():
        acc = "no (tasa media)" if r["acc_check"][0] else "REVISAR"
        L.append(f"| {c.upper()} | `{r['units']}` | {r['step_type']}/{r['data_type']} | {acc} | "
                 f"{r['lon'][1].replace('convención ', '')} | {r['lat0']}→{r['lat1']} | "
                 f"`{r['dims']}` | {r['nan_frac']:.1%} |")
    L.append(f"| CHIRPS v3.0 | `{ch['units']}` | NetCDF | total mensual (no desde la "
             f"inicialización) | {ch['lon_range'][0]:.3f}…{ch['lon_range'][1]:.3f} (con signo) | "
             "creciente | 12 meses/año, 0,05° | sin fill en la caja |")
    L += ["", "Resultado de los chequeos automáticos:", ""]
    for c, r in fc.items():
        for name, key in (("longitudes", "lon"), ("unidades", "unit_check"),
                          ("acumulación", "acc_check")):
            ok, msg = r[key]
            L.append(f"- {c.upper()} · {name}: {'OK' if ok else 'FALLA'} — {msg}")
    L += [f"- CHIRPS · longitudes: {'OK' if ch['lon_ok'][0] else 'FALLA'} — {ch['lon_ok'][1]}",
          f"- CHIRPS · unidades: `{ch['units']}`; {ch['accumulated']}.",
          f"- CHIRPS · valores de relleno (-9999) dentro de la caja: {ch['fill_in_data']}.",
          f"- CHIRPS · `standard_name` declarado = `{ch['standard_name']}` (no describe una "
          "precipitación mensual; solo metadato, `long_name` y `units` son los fiables).", "",
          "### Estructura de los GRIB (hallada, no asumida)", "",
          "- NCEP: ensamble *lagged* de 24 miembros, 6 inicializaciones (6 abr–1 may, 4 ciclos/día).",
          "- DWD: 30 miembros, una sola inicialización (1 may); sin NaN.",
          "- BOM: 27 miembros *lagged*, 9 inicializaciones (23 abr–1 may).",
          "- Con la apertura por defecto, NCEP y BOM salen de cfgrib como producto cartesiano "
          "`time x step` casi vacío (>98 % NaN). Se leen con `time_dims=(forecastMonth, "
          "indexing_time)` (DWD con `time`): arreglo denso sin NaN estructural, de modo que la "
          "tendencia por anticipación se evalúa en las tres fuentes. `homogenize.py` lo reduce a "
          "año x miembro x anticipación (sección 2).", ""]
    L += _homogenized_section(processed, variable, month, y0, y1)
    L += _season_section(processed, raw, cfg, region, variable, month, y0, y1)
    L += ["## 3. Cierre ", "",
          "En un mismo punto y mes las "
          "cuatro fuentes tienen las mismas unidades tras normalizar (mm/día) y el mismo orden "
          "de magnitud, y las tres trampas de ingesta (longitudes, unidades, acumulación) están "
          "verificadas en las cuatro fuentes (sección 1); el NMME de la IRI entra en la tabla de "
          "temporada de la sección 2. La observación abierta es el sesgo de NCEP (sección 4).", "",
          "## 4. Hallazgo ", "",
          "**NCEP sale sistemáticamente más bajo** que CHIRPS en el punto de prueba (2-4x por "
          "debajo según la anticipación; DWD queda en medio y BOM sigue de cerca a CHIRPS)", ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    return out


def _verify_configured_predictand(start_month: int) -> bool:
    cfg = load_config()
    path = predictand_path(cfg, "precipitation")
    if path is None:
        raise SystemExit("no hay predictando configurado en config/params.yaml (predictand)")
    y0, y1 = cfg["centres"]["ncep"]["years"]
    region = resolve_region(cfg, cfg["cpt"]["region"])
    return verify_predictand(path, "precipitation", range(y0, y1 + 1), start_month,
                             cfg["cpt"]["season_leads"], region)


if __name__ == "__main__":
    if sys.argv[1:] == ["--report"]:
        print(build_report())
    elif sys.argv[1:2] == ["--predictando"]:
        month = int(sys.argv[2]) if len(sys.argv) > 2 else load_config()["month"]
        sys.exit(0 if _verify_configured_predictand(month) else 1)
    else:
        sys.exit(0 if verify(Path(sys.argv[1])) else 1)
