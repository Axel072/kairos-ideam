import numpy as np
import pytest
import xarray as xr

from ideam_seasonal import cpt, homogenize
from test_homogenize import _dense_ds


def _field(values, years=(1993, 1994)):
    return xr.DataArray(np.asarray(values, dtype=float), dims=("year", "lat", "lon"),
                        coords={"year": list(years), "lat": [0.5, 1.5], "lon": [-71.5, -70.5]},
                        attrs={"units": "mm/day"})


def test_season_label_crosses_year():
    assert cpt.season_label(2026, 10, [2, 3, 4]) == "2026-11/2027-01"
    assert cpt.season_label(2025, 5, [2, 3, 4]) == "2025-06/2025-08"


def test_write_cpt_blocks_and_north_first(tmp_path):
    da = _field(np.arange(8).reshape(2, 2, 2))
    path = cpt.write_cpt(da, tmp_path / "X.txt", "precipitation_ncep", 10, [2, 3, 4])
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == cpt.CPT_HEADER and lines[1] == "cpt:nfields=1"
    tags = [l for l in lines if l.startswith("cpt:field=")]
    assert len(tags) == 2
    assert "cpt:T=1993-11/1994-01" in tags[0] and "cpt:S=1993-10-01T00:00" in tags[0]
    assert "cpt:L=1.5 months" in tags[0]
    assert lines[3] == "\t-71.5\t-70.5"
    assert lines[4].split("\t") == ["1.5", "2", "3"]


def test_ensemble_is_equal_weight_mean():
    out = cpt.ensemble({"a": _field(np.zeros((2, 2, 2))), "b": _field(np.full((2, 2, 2), 3.0))})
    np.testing.assert_allclose(out.values, 1.5)


def test_ensemble_does_not_fill_nan_silently():
    a = _field(np.zeros((2, 2, 2)))
    b = _field(np.full((2, 2, 2), 3.0))
    b[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="tiene NaN"):
        cpt.ensemble({"a": a, "b": b})


def test_ensemble_rejects_different_grid():
    b = _field(np.zeros((2, 2, 2))).assign_coords(lon=[-72.5, -71.5])
    with pytest.raises(ValueError):
        cpt.ensemble({"a": _field(np.zeros((2, 2, 2))), "b": b})


def test_reduce_dense_temperature_in_celsius():
    ds = _dense_ds()
    ds["tprate"] = xr.full_like(ds["tprate"], 300.0)
    ds["tprate"].attrs["units"] = "K"
    out = homogenize.reduce_dense(ds, "indexing_time", 5, 6)
    assert "tas" in out and out["tas"].attrs["units"] == "Celsius"
    np.testing.assert_allclose(out["tas"].values, 300.0 - 273.15)


def test_season_mean_averages_members_and_leads():
    out = homogenize.reduce_dense(_dense_ds(), "indexing_time", 5, 6)
    m = cpt.season_mean(out, [2, 3, 4])
    np.testing.assert_allclose(m.values, np.mean([2, 3, 4, 102, 103, 104]))


def test_write_log_reports_members(tmp_path):
    cfg = {"centres": {"ncep": {"system": "2"}}, "cpt": {"regions": {}},
           "area": {"north": 6, "west": -76, "south": 0, "east": -70}}
    files = {"ncep": {"X": tmp_path / "X.txt", "Z": tmp_path / "Z.txt"}}
    region = cpt.resolve_region(cfg, "prueba")
    log = cpt.write_log(tmp_path / "r.md", cfg, "precipitation", 2026, 10, [2, 3, 4], region,
                        ["ncep"], {"ncep": (24, 120)}, files, _field(np.zeros((2, 2, 2))))
    text = log.read_text(encoding="utf-8")
    assert "| ncep | 2 | 24 | 120 | X.txt | Z.txt |" in text
    assert "2026-11/2027-01" in text and "1993–1994" in text
    assert "N 6, W -76, S 0, E -70" in text


def test_write_log_says_when_longitudes_were_converted(tmp_path):
    cfg = {"centres": {"ncep": {"system": "2"}, "dwd": {"system": "22"}}, "cpt": {"regions": {}},
           "area": {"north": 6, "west": -76, "south": 0, "east": -70}}
    files = {c: {"X": tmp_path / "X.txt", "Z": tmp_path / "Z.txt"} for c in ("ncep", "dwd")}
    region = cpt.resolve_region(cfg, "global")
    log = cpt.write_log(tmp_path / "r.md", cfg, "precipitation", 2026, 11, [2, 3, 4], region,
                        ["ncep", "dwd"], {"ncep": (24, 124), "dwd": (30, 50)}, files,
                        _field(np.zeros((2, 2, 2))),
                        lon_original={"ncep": "0..360", "dwd": "0..360"})
    assert "| Longitudes | dwd, ncep: el CDS las entregó en 0..360 y se convirtieron a -180..180 |"         in log.read_text(encoding="utf-8")
    log = cpt.write_log(tmp_path / "r2.md", cfg, "precipitation", 2026, 11, [2, 3, 4], region,
                        ["ncep", "dwd"], {"ncep": (24, 124), "dwd": (30, 50)}, files,
                        _field(np.zeros((2, 2, 2))),
                        lon_original={"ncep": "-180..180", "dwd": "-180..180"})
    assert "con signo (-180..180) en el CDS; sin conversión" in log.read_text(encoding="utf-8")


def _log_text(tmp_path, nmme_lon):
    cfg = {"centres": {"ncep": {"system": "2"}, "dwd": {"system": "22"}}, "cpt": {"regions": {}},
           "area": {"north": 6, "west": -76, "south": 0, "east": -70}}
    files = {c: {"X": tmp_path / "X.txt", "Z": tmp_path / "Z.txt"} for c in ("ncep", "dwd", "nmme")}
    log = cpt.write_log(tmp_path / "r3.md", cfg, "precipitation", 2026, 11, [2, 3, 4],
                        cpt.resolve_region(cfg, "global"), ["ncep", "dwd"],
                        {"ncep": (24, 124), "dwd": (30, 50)}, files, _field(np.zeros((2, 2, 2))),
                        nmme_status={"A": "entra"}, lon_original={"ncep": "-180..180", "dwd": "-180..180"},
                        nmme_lon=nmme_lon)
    return log.read_text(encoding="utf-8")


def test_check_years_detects_a_missing_year_in_the_middle():
    cpt.check_years("ncep", [1993, 1994, 1995], 1993, 1995)
    with pytest.raises(ValueError, match=r"faltan \[1994\]"):
        cpt.check_years("ncep", [1993, 1995], 1993, 1995)  # mismo primer y último año
    with pytest.raises(ValueError, match="no cubre 1993–1996"):
        cpt.check_years("ncep", [1993, 1994, 1995], 1993, 1996)


def test_write_log_nmme_longitudes_follow_the_received_grid(tmp_path):
    text = _log_text(tmp_path, {"A": "-180..180", "B": "-180..180"})
    assert "NMME (IRI): A, B ya con signo |" in text
    text = _log_text(tmp_path, {"A": "0..360", "B": "-180..180"})
    assert "NMME (IRI): A en 0..360 y convertidos a -180..180; B ya con signo" in text
    assert "0..359" not in text
