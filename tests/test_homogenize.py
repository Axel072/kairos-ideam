import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ideam_seasonal import common, homogenize

F = 1 / 86_400_000  # mm/día -> m s**-1


def _dense_ds(starts=("1993-05-01",), lon=(-70.5,)):
    """2 miembros, forecastMonth 1..6, lectura densa; vale miembro*100 + lead mm/día."""
    arr = np.empty((2, len(starts), 6, 2, len(lon)))
    for m in range(2):
        for lead in range(6):
            arr[m, :, lead] = (m * 100 + lead + 1) * F
    return xr.Dataset(
        {"tprate": (("number", "indexing_time", "forecastMonth", "latitude", "longitude"), arr,
                    {"units": "m s**-1"})},
        coords={"number": [0, 1], "indexing_time": np.array(starts, dtype="datetime64[ns]"),
                "forecastMonth": np.arange(1, 7), "latitude": [1.5, 0.5], "longitude": list(lon)})


def _reduce(ds, month=5, n=6, td="indexing_time"):
    return homogenize.reduce_dense(ds, td, month, n)


def test_reduce_dense_maps_member_year_lead():
    out = _reduce(_dense_ds())
    assert out["pr"].dims == ("year", "member", "lead", "lat", "lon")
    assert out["pr"].sizes["lead"] == 6 and not out["pr"].isnull().any()
    assert list(out["lat"].values) == [0.5, 1.5]
    np.testing.assert_allclose(out["pr"].sel(year=1993, member=1, lead=3).values.ravel(), 103)
    assert list(out["target_month"].values) == [5, 6, 7, 8, 9, 10]
    assert out.attrs["lon_original"] == "-180..180"


def test_reduce_dense_rejects_unknown_unit():
    ds = _dense_ds()
    ds["tprate"].attrs["units"] = "m"
    with pytest.raises(ValueError):
        _reduce(ds)


def test_reduce_dense_rejects_partial_fill():
    ds = _dense_ds()
    ds["tprate"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="celdas parciales"):
        _reduce(ds)


def test_reduce_dense_names_members_without_data():
    ds = _dense_ds()
    ds["tprate"][1] = np.nan
    with pytest.raises(ValueError, match=r"miembros sin ningún dato: \[1\]"):
        _reduce(ds)


def test_reduce_dense_checks_start_month_and_leads():
    with pytest.raises(ValueError, match="día 1 del mes 5"):
        _reduce(_dense_ds(("1993-04-26",)))
    with pytest.raises(ValueError, match="forecastMonth"):
        _reduce(_dense_ds(), n=5)


def test_reduce_dense_january_start_uses_nominal_year():
    out = _reduce(_dense_ds(("1993-01-01", "1994-01-01")), month=1)
    assert out["year"].values.tolist() == [1993, 1994]
    assert list(out["target_month"].values) == [1, 2, 3, 4, 5, 6]


def test_reduce_dense_season_crossing_year_target_months():
    out = _reduce(_dense_ds(("1993-11-01",)), month=11)
    assert list(out["target_month"].values) == [11, 12, 1, 2, 3, 4]


def test_reduce_dense_single_start_without_time_dim():
    ds = _dense_ds().isel(indexing_time=0)
    out = _reduce(ds)
    assert out["pr"].sizes["year"] == 1 and not out["pr"].isnull().any()


def test_reduce_dense_lleva_longitudes_0_360_a_con_signo():
    ds = _dense_ds(lon=(289.5, 10.5))
    ds["tprate"][..., 1] *= 2
    out = _reduce(ds)
    assert list(out["lon"].values) == [-70.5, 10.5] and out.attrs["lon_original"] == "0..360"
    ref = _reduce(_dense_ds())["pr"].isel(lon=0)
    np.testing.assert_allclose(out["pr"].isel(lon=0), ref)
    np.testing.assert_allclose(out["pr"].isel(lon=1), 2 * ref)


def test_reduce_dense_rejects_duplicated_longitudes():
    with pytest.raises(ValueError, match="repetidas"):
        _reduce(_dense_ds(lon=(0.5, 360.5)))


class _Bomb(xr.backends.BackendArray):
    """Arreglo perezoso que falla si alguien intenta leerlo (el cubo cartesiano)."""

    def __init__(self, shape):
        self.shape, self.dtype = shape, np.dtype("float32")

    def __getitem__(self, key):
        return xr.core.indexing.explicit_indexing_adapter(
            key, self.shape, xr.core.indexing.IndexingSupport.BASIC, self._get)

    def _get(self, key):
        raise AssertionError("se intentó cargar el cubo cartesiano")


def _cartesian(times):
    """Apertura por defecto de cfgrib: solo coordenadas importan; los datos explotan al leerlos."""
    shape = (2, len(times), 36, 2, 1)
    var = xr.Variable(("number", "time", "step", "latitude", "longitude"),
                      xr.core.indexing.LazilyIndexedArray(_Bomb(shape)), {"units": "m s**-1"})
    return xr.Dataset({"tprate": var}, coords={
        "number": [0, 1], "time": np.array(times, dtype="datetime64[ns]"), "step": np.arange(36),
        "latitude": [1.5, 0.5], "longitude": [-70.5]})


def _headers(dense):
    """Cabeceras de un GRIB que contiene exactamente lo que trae `dense`."""
    td = "indexing_time" if "indexing_time" in dense.coords else "time"
    starts = pd.DatetimeIndex(np.atleast_1d(dense[td].values))
    members = dense["number"].values if "number" in dense.coords else np.array([0])
    num, st, lead = (a.ravel() for a in np.meshgrid(members, starts,
                                                    dense["forecastMonth"].values, indexing="ij"))
    nominal = np.array([int(t.strftime("%Y%m%d")) for t in pd.DatetimeIndex(st)])
    valid = np.array([int((pd.Timestamp(t) + pd.DateOffset(months=int(m))).strftime("%Y%m%d"))
                      for t, m in zip(st, lead)])
    return {"number": num.astype("int64"), "data_date": nominal,
            "indexing_date": nominal if td == "indexing_time" else np.full_like(nominal, -1),
            "lead": lead.astype("int64"), "valid_date": valid,
            "valid_time": np.zeros_like(nominal)}


@pytest.fixture
def fake_grib(monkeypatch):
    """open_dense sin GRIB: apertura por defecto (con bomba), apertura densa y cabeceras a elegir."""
    calls = {}

    def setup(times, dense):
        monkeypatch.setattr(common, "open_grib", lambda p: _cartesian(times))

        def fake_open(path, engine=None, backend_kwargs=None):
            calls["time_dims"] = backend_kwargs["time_dims"]
            return dense
        monkeypatch.setattr(common.xr, "open_dataset", fake_open)
        calls["headers"] = _headers(dense)  # los tests pueden alterarlas
        monkeypatch.setattr(common, "grib_headers", lambda p: calls["headers"])
        return calls
    return setup


LAGGED_NOV = ["1993-10-03", "1993-10-28", "1993-11-01T00:12", "1994-10-05", "1994-11-01"]  # NCEP: 00:06…00:18


def test_open_dense_lagged_uses_indexing_time_and_never_reads_the_cube(fake_grib):
    calls = fake_grib(LAGGED_NOV, _dense_ds(("1993-11-01", "1994-11-01")))
    ds, td = common.open_dense("x.grib", start_month=11)
    assert td == "indexing_time" and calls["time_dims"] == ("forecastMonth", "indexing_time")
    out = homogenize.reduce_dense(ds, td, 11, 6)  # tampoco toca el cubo
    assert out["year"].values.tolist() == [1993, 1994]


def test_open_dense_january_lagged_inits_in_december(fake_grib):
    fake_grib(["1992-12-05", "1992-12-28", "1993-01-01", "1993-12-10", "1994-01-01"],
              _dense_ds(("1993-01-01", "1994-01-01")))
    ds, td = common.open_dense("x.grib", start_month=1)
    assert td == "indexing_time"


def test_open_dense_one_start_per_year_uses_time(fake_grib):
    dense = _dense_ds(("1993-05-01", "1994-05-01")).rename(indexing_time="time")
    calls = fake_grib(["1993-05-01", "1994-05-01"], dense)
    _, td = common.open_dense("x.grib", start_month=5)
    assert td == "time" and calls["time_dims"] == ("forecastMonth", "time")


def test_open_dense_rejects_orphan_initialisation(fake_grib):
    fake_grib(["1993-07-01", "1993-10-28", "1993-11-01", "1994-11-01", "1994-10-20"],
              _dense_ds(("1993-11-01", "1994-11-01")))
    with pytest.raises(ValueError, match="sin inicio nominal"):
        common.open_dense("x.grib")


def test_open_dense_rejects_collapsed_years(fake_grib):
    dense = _dense_ds(("1993-05-01",)).isel(indexing_time=0).rename(indexing_time="time")
    fake_grib(["1993-05-01", "1994-05-01", "1995-05-01"], dense)
    with pytest.raises(ValueError, match="1 en time y 3|en `time`"):
        common.open_dense("x.grib")


def test_open_dense_checks_start_month(fake_grib):
    fake_grib(LAGGED_NOV, _dense_ds(("1993-11-01", "1994-11-01")))
    with pytest.raises(ValueError, match="no son el día 1 del mes 5"):
        common.open_dense("x.grib", start_month=5)


def test_open_dense_rejects_two_nominal_starts_in_one_year(fake_grib):
    fake_grib(["1993-05-01", "1993-11-01"], _dense_ds(("1993-05-01", "1993-11-01")))
    with pytest.raises(ValueError, match="más de un inicio nominal por año"):
        common.open_dense("x.grib")


def test_open_dense_names_a_single_member_grib(fake_grib):
    fake_grib(["1993-04-26", "1993-05-01"], _dense_ds(("1993-05-01",)).isel(number=0, drop=True))
    with pytest.raises(ValueError, match="sin dimensión 'number'"):
        common.open_dense("x.grib")


def test_header_guard_accepts_consistent_headers(fake_grib):
    fake_grib(LAGGED_NOV, _dense_ds(("1993-11-01", "1994-11-01")))
    common.open_dense("x.grib", start_month=11)


def test_header_guard_rejects_collapsed_members(fake_grib):
    calls = fake_grib(LAGGED_NOV, _dense_ds(("1993-11-01", "1994-11-01")))
    calls["headers"]["number"] = np.concatenate([calls["headers"]["number"]] * 2)  # mensajes de más
    for k in ("data_date", "indexing_date", "lead", "valid_date", "valid_time"):
        calls["headers"][k] = np.concatenate([calls["headers"][k]] * 2)
    with pytest.raises(ValueError, match="claves .* distintas"):
        common.open_dense("x.grib", start_month=11)


def test_header_guard_rejects_missing_combinations(fake_grib):
    calls = fake_grib(LAGGED_NOV, _dense_ds(("1993-11-01", "1994-11-01")))
    calls["headers"] = {k: v[:-1] for k, v in calls["headers"].items()}  # falta un mensaje
    with pytest.raises(ValueError, match="mensajes"):
        common.open_dense("x.grib", start_month=11)


def test_header_guard_rejects_wrong_lead_mapping(fake_grib):
    calls = fake_grib(LAGGED_NOV, _dense_ds(("1993-11-01", "1994-11-01")))
    calls["headers"]["valid_date"] = calls["headers"]["valid_date"] + 100  # un mes corrido
    with pytest.raises(ValueError, match="forecastMonth no corresponde a validityDate"):
        common.open_dense("x.grib", start_month=11)


def test_header_guard_rejects_valid_time_off_the_first_day(fake_grib):
    calls = fake_grib(LAGGED_NOV, _dense_ds(("1993-11-01", "1994-11-01")))
    calls["headers"]["valid_date"] = calls["headers"]["valid_date"] + 14
    with pytest.raises(ValueError, match="día 1"):
        common.open_dense("x.grib", start_month=11)


def test_header_guard_rejects_nominal_dates_that_differ_from_dense(fake_grib):
    calls = fake_grib(LAGGED_NOV, _dense_ds(("1993-11-01", "1994-11-01")))
    calls["headers"]["indexing_date"] = calls["headers"]["indexing_date"] - 10000  # un año antes
    calls["headers"]["valid_date"] = calls["headers"]["valid_date"] - 10000
    with pytest.raises(ValueError, match="inicios nominales de las cabeceras"):
        common.open_dense("x.grib", start_month=11)


def test_chirps_lead1_is_start_month(tmp_path):
    """lead 1 debe ser el mes de inicio (mayo), no el anterior."""
    days = (pd.date_range("2000-01-01", periods=12, freq="MS") - pd.Timestamp("1980-01-01")).days
    dim = pd.date_range("2000-01-01", periods=12, freq="MS").days_in_month.to_numpy()
    vals = (np.arange(1, 13) * dim)[:, None, None] * np.ones((12, 2, 2))  # mm/month => mm/día = mes
    ds = xr.Dataset({"precip": (("time", "latitude", "longitude"), vals.astype("float32"),
                                {"units": "mm/month", "_FillValue": np.float32(-9999)})},
                    coords={"time": ("time", days.astype("float64"), {"units": "days since 1980-1-1 0:0:0"}),
                            "latitude": [0.025, 0.075], "longitude": [-75.975, -75.925]})
    p = tmp_path / "chirps_v3_2000_box.nc"
    ds.to_netcdf(p)
    out = homogenize.chirps_by_lead([p], np.array([2000]), start_month=5, n_leads=6)
    np.testing.assert_allclose(out.isel(year=0, lat=0, lon=0).values, [5, 6, 7, 8, 9, 10])
