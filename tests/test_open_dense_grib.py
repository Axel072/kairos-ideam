"""open_dense con GRIB reales: fixtures de unos KB recortados de la caja de prueba
(miembros 0 a 2, años 1993-1994, mayo; ver tests/data) y, si existen, los de data/raw."""
import re
import warnings
from pathlib import Path

import eccodes
import numpy as np
import pytest

from ideam_seasonal import common, homogenize

DATA = Path(__file__).parent / "data"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_lagged_mini_uses_indexing_time():
    ds, td = common.open_dense(DATA / "ncep_lagged_mini.grib", start_month=5)
    assert td == "indexing_time"
    assert dict(ds.sizes) == {"number": 3, "forecastMonth": 6, "indexing_time": 2,
                                   "latitude": 6, "longitude": 6}


def test_one_start_per_year_mini_uses_time():
    ds, td = common.open_dense(DATA / "dwd_anual_mini.grib", start_month=5)
    assert td == "time" and ds.sizes["time"] == 2


@pytest.mark.parametrize("name", ["ncep_lagged_mini", "dwd_anual_mini"])
def test_reduce_grib_mini_is_dense_and_in_mm_day(name):
    out = homogenize.reduce_grib(DATA / f"{name}.grib", 5, 6)
    assert out["pr"].dims == ("year", "member", "lead", "lat", "lon")
    assert out["pr"].shape == (2, 3, 6, 6, 6) and not out["pr"].isnull().any()
    assert out["year"].values.tolist() == [1993, 1994]
    assert 0 < float(out["pr"].mean()) < 40


def _rewrite(src: Path, dst: Path, **keys):
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        while (h := eccodes.codes_grib_new_from_file(fi)) is not None:
            for k, v in keys.items():
                eccodes.codes_set(h, k, v(eccodes.codes_get_long(h, k)))
            eccodes.codes_write(h, fo)
            eccodes.codes_release(h)


def test_renumbered_members_are_rejected_not_collapsed(tmp_path):
    """Con números de miembro repetidos entre inicializaciones (aquí 0,1,2 -> 0,1,0) cfgrib se
    queda con el primer mensaje de cada clave: sin la guardia pasaba de 36 mensajes a 24 campos."""
    bad = tmp_path / "ncep_renumbered.grib"
    _rewrite(DATA / "ncep_lagged_mini.grib", bad, perturbationNumber=lambda n: n % 2)
    with pytest.raises(ValueError, match="claves .* distintas"):
        common.open_dense(bad, start_month=5)


def test_headers_of_mini_grib():
    h = common.grib_headers(DATA / "ncep_lagged_mini.grib")
    assert h["number"].size == 36 and set(h["lead"]) == {1, 2, 3, 4, 5, 6}
    assert (h["valid_date"] % 100 == 1).all() and (h["indexing_date"] // 100 % 100 == 5).all()


def _real_cases():
    out = []
    for p in sorted(RAW.glob("*_*_*_*.grib")) if RAW.exists() else []:
        if not re.search(r"_(box|colombia)\.grib$", p.name):
            continue
        m = re.search(r"_m(\d\d)_", p.name) or re.search(r"_f\d{4}(\d\d)_", p.name)
        out.append(pytest.param(p, int(m.group(1)), id=p.name))
    return out


@pytest.mark.skipif(not _real_cases(), reason="no hay GRIB reales en data/raw")
@pytest.mark.parametrize("path,month", _real_cases())
def test_guard_has_no_false_positives_on_real_gribs(path, month):
    ds, td = common.open_dense(path, start_month=month)
    assert td in ("indexing_time", "time")
