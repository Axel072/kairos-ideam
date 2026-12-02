"""Reduce los GRIB a (year, member, lead) y CHIRPS a la rejilla de los modelos, en mm/día.

Uso:  python -m ideam_seasonal.homogenize
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ideam_seasonal.common import (CENTRES, VARIABLES, apply_conversion, chirps_path, conversion,
                                   get_units, load_config, open_chirps, open_dense, processed_path,
                                   raw_path, resolve_region, variable_of)


def reduce_dense(ds: xr.Dataset, td: str, start_month: int, n_leads: int) -> xr.Dataset:
    """(number, año nominal, forecastMonth) -> (year, member, lead); `td` es la dimensión de tiempo.

    No conserva la fecha real de cada miembro lagged (`init_time`): solo se conoce el inicio nominal.
    """
    da = ds[next(iter(ds.data_vars))]
    if td not in da.dims:  # un solo inicio (p. ej. un pronóstico DWD)
        da = da.expand_dims(td)
    var = variable_of(da)
    conv = conversion(da)  # falla antes de leer si la unidad no sirve
    leads = da["forecastMonth"].values
    if list(leads) != list(range(1, n_leads + 1)):
        raise ValueError(f"forecastMonth {list(leads)} no es 1..{n_leads}; mapeo de anticipación dudoso")
    nominal = pd.DatetimeIndex(da[td].values)
    if not ((nominal.month == start_month) & (nominal.day == 1)).all():
        raise ValueError(f"inicios nominales {nominal} no son el día 1 del mes {start_month}")
    # cargar en el orden del archivo: leer a través de un transpose perezoso pide ~10 GB en global
    da = da.load().transpose("number", td, "forecastMonth", "latitude", "longitude")
    out = np.ascontiguousarray(
        np.swapaxes(apply_conversion(da.values, conv), 0, 1), dtype="float32")
    members = da["number"].values
    if np.isnan(out).any():
        empty = members[np.isnan(out).all(axis=(0, 2, 3, 4))]
        partial = np.isnan(out).any(axis=(3, 4)) & ~np.isnan(out).all(axis=(3, 4))
        raise ValueError(
            f"el arreglo reducido tiene {np.isnan(out).mean():.2%} NaN; no se rellena"
            + (f" (miembros sin ningún dato: {list(map(int, empty))})" if len(empty) else "")
            + f" (celdas parciales: {int(partial.sum())})")

    lat, lon = ds["latitude"].values, ds["longitude"].values
    lon_original = "0..360" if lon.max() > 180 else "-180..180"
    if lon.max() > 180:  # el CDS global llega en 0..360; el proyecto usa -180..180
        lon = ((lon + 180) % 360) - 180
    if np.unique(lon).size != lon.size:
        raise ValueError(f"longitudes repetidas tras normalizar a -180..180: {np.sort(lon)[:4]}…")
    lat_order, lon_order = np.argsort(lat, kind="stable"), np.argsort(lon, kind="stable")
    if not (np.array_equal(lat_order, np.arange(lat.size))
            and np.array_equal(lon_order, np.arange(lon.size))):
        out = out[..., lat_order[:, None], lon_order[None, :]]
        lat, lon = lat[lat_order], lon[lon_order]

    res = xr.Dataset(
        {var.short: (("year", "member", "lead", "lat", "lon"), out,
                     {"units": var.units, "source_units": get_units(da),
                      "long_name": var.long_name})},
        coords={"year": nominal.year.values, "member": members, "lead": np.arange(1, n_leads + 1),
                "lat": lat, "lon": lon},
        attrs={"variable": var.key, "lon_original": lon_original})
    return res.assign_coords(
        target_month=("lead", (start_month - 1 + np.arange(n_leads)) % 12 + 1))


def reduce_grib(path: Path, start_month: int, n_leads: int) -> xr.Dataset:
    ds, td = open_dense(path, start_month)
    return reduce_dense(ds, td, start_month, n_leads)


def monthly_mean(ds: xr.Dataset) -> xr.DataArray:
    """Promedio simple de todos los miembros (decisión del cliente)."""
    return ds[VARIABLES[ds.attrs["variable"]].short].mean("member", keep_attrs=True)


def chirps_by_lead(paths: list[Path], years: np.ndarray, start_month: int, n_leads: int):
    """CHIRPS (mm/día) por (year, lead): el mes calendario `start_month + lead - 1`."""
    by_year = {}
    for p in paths:
        ds = open_chirps(p)
        da = ds["precip"]
        if "scale_factor" in da.attrs:
            raise ValueError("CHIRPS trae scale_factor; la lectura sin escalar sería errónea")
        fill = da.attrs.get("_FillValue")
        da = da.astype("float64")
        if fill is not None:
            da = da.where(da != fill)
        da = da / da["time"].dt.days_in_month  
        by_year[int(da["time"].dt.year[0])] = da
    arrs = []
    for y in years:
        m = start_month + np.arange(n_leads)  
        if m.max() > 12:
            raise ValueError("leads cruzan de año; no soportado todavía")
        t = [pd.Timestamp(int(y), int(mm), 1) for mm in m]
        arrs.append(by_year[int(y)].sel(time=t).rename(time="lead").assign_coords(lead=np.arange(1, n_leads + 1)))
    pr = xr.concat(arrs, dim=xr.DataArray(years, dims="year", name="year"))
    pr = pr.rename(latitude="lat", longitude="lon").sortby("lat").drop_vars("time", errors="ignore")
    pr.attrs = {"units": "mm/day", "source_units": "mm/month"}
    return pr


def chirps_to_model_grid(pr: xr.DataArray, lat: np.ndarray, lon: np.ndarray,
                         step: float = 1.0) -> xr.DataArray:
    """Promedio por celda de `step`° centrada en las coordenadas del modelo (20x20 celdas)."""
    cell_lat = xr.DataArray(np.floor(pr["lat"].values / step) * step + step / 2, dims="lat")
    cell_lon = xr.DataArray(np.floor(pr["lon"].values / step) * step + step / 2, dims="lon")
    g = pr.assign_coords(cell_lat=cell_lat, cell_lon=cell_lon)
    n_block = round(step / abs(float(pr["lat"][1] - pr["lat"][0])))
    sizes = g["cell_lat"].to_series().value_counts().unique(), g["cell_lon"].to_series().value_counts().unique()
    if any(list(s) != [n_block] for s in sizes):
        raise ValueError(f"bloques de CHIRPS no uniformes de {n_block} celdas: {sizes}")
    out =g.groupby("cell_lat").mean("lat").groupby("cell_lon").mean("lon")
    out = out.rename(cell_lat="lat", cell_lon="lon").sel(lat=lat, lon=lon, method="nearest")
    if not (np.allclose(out["lat"], lat) and np.allclose(out["lon"], lon)):
        raise ValueError("las celdas de CHIRPS no coinciden con la rejilla de los modelos")
    out.attrs = pr.attrs
    return out


def build(raw: Path = Path("data") / "raw", processed: Path = Path("data") / "processed",
          variable: str = "precipitation") -> Path:
    cfg = load_config()
    month, n_leads = cfg["month"], len(cfg["leadtime_months"])
    region = resolve_region(cfg, "prueba")
    out_path = processed_path(processed, variable, month, region)
    processed.mkdir(parents=True, exist_ok=True)
    out_path.unlink(missing_ok=True)

    groups = {}
    for c in CENTRES:
        groups[c] = reduce_grib(raw_path(raw, c, variable, month, region), month, n_leads)
    years = groups["ncep"]["year"].values
    for c, g in groups.items():
        if not np.array_equal(g["year"].values, years):
            raise ValueError(f"{c}: años distintos a NCEP")
    for c in ("dwd", "bom"):
        if not (np.allclose(groups[c]["lat"], groups["ncep"]["lat"]) and
                np.allclose(groups[c]["lon"], groups["ncep"]["lon"])):
            raise ValueError(f"{c}: rejilla distinta a NCEP")

    for c in CENTRES:
        short = VARIABLES[groups[c].attrs["variable"]].short
        groups[c][f"{short}_mensual"] = monthly_mean(groups[c])

    ch = chirps_by_lead(sorted(raw.glob(chirps_path(raw, "*", region).name)), years, month, n_leads)
    groups["chirps"] = ch.to_dataset(name="pr")
    groups["chirps_1deg"] = chirps_to_model_grid(
        ch, groups["ncep"]["lat"].values, groups["ncep"]["lon"].values).to_dataset(name="pr")

    for i, (name, ds) in enumerate(groups.items()):
        ds.attrs.update({"source": name, "start_month": month, "nota": "no se corrigió ni "
                         "normalizó nada; solo reducción de dimensiones y conversión a mm/día"})
        ds.to_netcdf(out_path, group=name, mode="w" if i == 0 else "a", engine="netcdf4")
    return out_path


if __name__ == "__main__":
    print(build())
