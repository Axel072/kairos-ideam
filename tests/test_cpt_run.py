import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from ideam_seasonal import common, cpt, cpt_run

CFG = {"area": {"north": 6, "west": -76, "south": 0, "east": -70},
       "cpt": {"regions": {"colombia": {"north": 14, "west": -82, "south": -5, "east": -66}}}}


def _field(values, years=(1993, 1994)):
    return xr.DataArray(np.asarray(values, dtype=float), dims=("year", "lat", "lon"),
                        coords={"year": list(years), "lat": [0.5, 1.5], "lon": [-71.5, -70.5]},
                        attrs={"units": "mm/day"})


STATIONS_Y = """xmlns:cpt=http://iri.columbia.edu/CPT/v10/
cpt:field=prcp, cpt:nrow=27, cpt:ncol=2, cpt:col=station, cpt:row=T, cpt:units=mm, cpt:missing=-999
\tA1\tB2
cpt:X\t-75\t-70
cpt:Y\t4\t1
""" + "".join(f"{1993 + k // 12}-{k % 12 + 1:02d}\t{10 * (k + 1)}\t{k + 1}\n" for k in range(27))


def test_batch_input_sequence():
    text = cpt_run.batch_input(CFG["area"], (1, 5))
    lines = text.splitlines()
    assert lines[:9] == ["612", "1", "X.txt", "6", "0", "-76", "-70", "1", "5"]
    assert lines[9:16] == ["2", "Y.txt", "6", "0", "-76", "-70", "3"]
    assert "311" in lines and "451" in lines and lines[-2:] == ["0", "0"]
    for code in cpt_run.OUTPUTS:
        assert lines[lines.index(code) + 1] == cpt_run.OUTPUTS[code]


def test_compare_grids_detects_changes(tmp_path):
    a = cpt.write_cpt(_field(np.arange(8).reshape(2, 2, 2)), tmp_path / "a.txt", "pr", 11, [2, 3, 4])
    b = cpt.write_cpt(_field(np.arange(8).reshape(2, 2, 2)), tmp_path / "b.txt", "pr", 11, [2, 3, 4])
    assert cpt_run.compare_grids(a, b)[0]
    c = cpt.write_cpt(_field(np.arange(8).reshape(2, 2, 2) + 0.5), tmp_path / "c.txt", "pr", 11,
                      [2, 3, 4])
    ok, msg = cpt_run.compare_grids(a, c)
    assert not ok and "5.0e-01" in msg


def test_read_cpt_grid_inherits_tags(tmp_path):
    """Como escribe CPT: el segundo bloque solo trae cpt:T."""
    p = tmp_path / "g.txt"
    p.write_text("xmlns:cpt=http://iri.columbia.edu/CPT/v10/\n"
                 "cpt:field=pr, cpt:T=1993-12/1994-02, cpt:nrow=2, cpt:ncol=1, cpt:missing=-999\n"
                 "\t-70.5\n0.5\t1\n1.5\t2\n"
                 "cpt:T=1994-12/1995-02\n\t-70.5\n1.5\t4\n0.5\t-999\n", encoding="utf-8")
    g = common.read_cpt_grid(p)
    assert list(g) == ["1993-12/1994-02", "1994-12/1995-02"]
    assert list(g["1993-12/1994-02"].lat.values) == [1.5, 0.5]  # norte a sur
    assert np.isnan(g["1994-12/1995-02"].sel(lat=0.5).item())


def test_compare_predictand_is_seasonal_sum(tmp_path):
    y = tmp_path / "Y.txt"
    y.write_text(STATIONS_Y, encoding="utf-8")
    # DJF 1993/94: A1 = 120+130+140, B2 = 12+13+14
    good = tmp_path / "Ycpt.txt"
    good.write_text("\tA1\tB2\n1993-12/1994-02\t390\t39\n", encoding="utf-8")
    assert cpt_run.compare_predictand(y, good, ["1993-12/1994-02"])[0]
    mean = tmp_path / "Ymean.txt"
    mean.write_text("\tA1\tB2\n1993-12/1994-02\t130\t13\n", encoding="utf-8")
    assert not cpt_run.compare_predictand(y, mean, ["1993-12/1994-02"])[0]
    assert not cpt_run.compare_predictand(y, good, ["1994-12/1995-02"])[0]  # otra temporada


def _cpt_label(t):
    """Como CPT: dentro de un solo año '1994-01/1994-03' sale '1994-01/03'."""
    return f"{t[:8]}{t[13:]}" if t[:4] == t[8:12] else t


def test_label_expands_the_abbreviation_cpt_uses_within_one_year():
    assert cpt_run._label("1994-01/03") == "1994-01/1994-03"
    assert cpt_run._label("1993-12/1994-02") == "1993-12/1994-02"
    assert cpt_run._label("1994-01/1994-03") == "1994-01/1994-03"


def test_compare_grids_accepts_cpt_abbreviated_season_labels(tmp_path):
    full = tmp_path / "X.txt"
    cpt.write_cpt(_field(np.arange(8.0).reshape(2, 2, 2)), full, "pr", 11, [3, 4, 5])
    text = full.read_text(encoding="utf-8")
    assert "cpt:T=1994-01/1994-03" in text
    short = tmp_path / "X_leido.txt"
    short.write_text(text.replace("1994-01/1994-03", "1994-01/03").replace("1995-01/1995-03",
                                                                          "1995-01/03"), encoding="utf-8")
    assert cpt_run.compare_grids(full, short)[0]


@pytest.mark.parametrize("abbreviated", [False, True])
@pytest.mark.parametrize("start,leads,first", [(12, [2, 3, 4], "1994-01/1994-03"),
                                               (11, [3, 4, 5], "1994-01/1994-03"),
                                               (11, [2, 3, 4], "1993-12/1994-02")])
def test_compare_predictand_season_that_starts_next_year(tmp_path, start, leads, first,
                                                         abbreviated):
    """Con inicio en dic (leads 2-4) o nov (3-5) la etiqueta empieza el año siguiente al hindcast."""
    months = [(1993 + k // 12, k % 12 + 1) for k in range(36)]
    y = tmp_path / "Y.txt"
    y.write_text("xmlns:cpt=http://iri.columbia.edu/CPT/v10/\n"
                 f"cpt:field=prcp, cpt:nrow={len(months)}, cpt:ncol=1, cpt:col=station, "
                 "cpt:row=T, cpt:units=mm, cpt:missing=-999\n\tA1\ncpt:X\t-75\ncpt:Y\t4\n"
                 + "".join(f"{a}-{m:02d}\t{a * 100 + m}\n" for a, m in months), encoding="utf-8")
    labels = [cpt.season_label(yy, start, leads) for yy in (1993, 1994)]
    assert labels[0] == first
    rows = "".join(f"{_cpt_label(t) if abbreviated else t}\t"
                   f"{sum(a * 100 + m for a, m in months if t[:7] <= f'{a}-{m:02d}' <= t[8:])}\n"
                   for t in labels)
    read = tmp_path / "Y_leido.txt"
    read.write_text("\tA1\n" + rows, encoding="utf-8")
    assert cpt_run.compare_predictand(y, read, labels)[0]
    assert not cpt_run.compare_predictand(y, read, labels[::-1])[0]


def test_forecast_table(tmp_path):
    (tmp_path / "pronostico.txt").write_text("\tA1\tB2\n2026-12/2027-02\t96.3\t0\n", encoding="utf-8")
    (tmp_path / "probabilidades.txt").write_text(
        "cpt:C=1\n\tA1\tB2\n2026-12/2027-02\t68\t50\ncpt:C=2\n\tA1\tB2\n2026-12/2027-02\t14\t12\n"
        "cpt:C=3\n\tA1\tB2\n2026-12/2027-02\t18\t38\n", encoding="utf-8")
    df = cpt_run.forecast_table(tmp_path)
    assert list(df["estacion"]) == ["A1", "B2"] and df.attrs["temporada"] == "2026-12/2027-02"
    np.testing.assert_allclose(df[["p_bajo", "p_normal", "p_sobre"]].sum(axis=1), 100)


def _fake_cpt(tmp_path, code: str) -> list[str]:
    script = tmp_path / "fake_cpt.py"
    script.write_text(code, encoding="utf-8")
    return [sys.executable, str(script)]


def test_endless_prompt_is_stopped(tmp_path):
    argv = _fake_cpt(tmp_path, "import sys\nwhile True:\n    sys.stdout.write(' Number of modes :  ')\n")
    with pytest.raises(cpt_run.CPTError, match="entrada no prevista.*Number of modes"):
        cpt_run.run_cpt_batch(Path("x"), Path("."), tmp_path, "612\n", 30, argv=argv)
    assert (tmp_path / "cpt_salida.log").exists()


def test_progress_meter_does_not_count_as_output(tmp_path, monkeypatch):
    monkeypatch.setattr(cpt_run, "MAX_OUTPUT_BYTES", 10_000)
    code = ("import sys\n"
            "for i in range(20000):\n"
            "    sys.stdout.write('\\\\ [%d%%]' % (i % 100) + '\\x08' * 9)\n"
            "print(' Done!')\n")
    argv = _fake_cpt(tmp_path, code)
    out = cpt_run.run_cpt_batch(Path("x"), Path("."), tmp_path, "0\n", 30, argv=argv)
    assert "Done!" in out and "%" not in out


def test_cpt_error_message_is_reported(tmp_path):
    argv = _fake_cpt(tmp_path, "print(' ERROR:  Unable to locate cpt.ini.')\n")
    with pytest.raises(cpt_run.CPTError, match="Unable to locate cpt.ini"):
        cpt_run.run_cpt_batch(Path("x"), Path("."), tmp_path, "0\n", 30, argv=argv)


def test_real_cpt_run_if_installed(tmp_path):
    """Corrida real si CPT y los archivos existen en esta máquina."""
    cfg = common.load_config()
    exe = Path(cfg["cpt_batch"]["exe"])
    x = Path("data") / "cpt" / "X_ncep_precipitation_i202611_colombia.txt"
    z = Path("data") / "cpt" / "Z_ncep_precipitation_i202611_colombia.txt"
    y = common.predictand_path(cfg, "precipitation")
    if not (exe.exists() and x.exists() and z.exists() and y and y.exists()):
        pytest.skip("CPT o los archivos de ejemplo no están en esta máquina")
    region = common.resolve_region(cfg, "colombia")
    r = cpt_run.run_one("ncep", x, y, z, tmp_path / "run", cfg["cpt_batch"], region,
                        [cpt.season_label(yy, 11, [2, 3, 4]) for yy in range(1993, 2017)])
    assert r.ok, r.checks
    assert r.goodness is not None and len(r.forecast) == 10


def test_batch_input_cpt17_has_no_z_output():
    lines = cpt_run.batch_input(CFG["area"], (1, 5), cpt_run.OUTPUTS_17).splitlines()
    assert "Z_leido_por_cpt" not in lines and "542" not in lines
    assert lines[lines.index("511") + 1] == "pronostico"


def test_forecast_file_read_cpt17(tmp_path):
    z = cpt.write_cpt(_field(np.ones((1, 2, 2)), years=(2026,)), tmp_path / "Z.txt", "pr", 11, [2, 3, 4])
    log = ("Forecast File\n Input Data      Z.txt\n Number of gridpoints   {n}\n"
           " Training Data\n Number of forecasts   1\n")
    assert cpt_run.forecast_file_read(z, log.format(n=4))[0]
    assert not cpt_run.forecast_file_read(z, log.format(n=3))[0]
    assert not cpt_run.forecast_file_read(z, "sin resumen")[0]


def test_run_labels():
    assert [cpt_run.run_label(n) for n in ("ncep", "promedio", "promedio_nmme", "nmme")] == \
        ["A", "B", "C", "NMME"]


BS = bytes([92])  # barra invertida: un cuadro del medidor es "\ [12%]" + retrocesos
BACK = b"\x08" * 9


def _frames(n=50):
    spin = [BS, b"/", b"-", b"|"]
    return b"".join(spin[i % 4] + b" [%d%%]" % (i % 100) + BACK for i in range(n))


def test_progress_filter_keeps_text_and_drops_frames():
    raw = b"abc " + _frames() + b"- [5%] fin" + _frames(3) + b" xyz"
    f = cpt_run.ProgressFilter()
    assert f.feed(raw) + f.flush() == b"abc - [5%] fin xyz"


def test_progress_filter_same_result_with_any_split():
    import random
    raw = b"abc " + _frames(30) + b"- [5%] fin" + _frames(5) + b"xyz" + b"a" + BS + b"b"
    whole = cpt_run.ProgressFilter().feed(raw)
    expected = (lambda f: f.feed(raw) + f.flush())(cpt_run.ProgressFilter())
    for seed in range(100):
        rnd, f, out, i = random.Random(seed), cpt_run.ProgressFilter(), b"", 0
        while i < len(raw):
            n = rnd.randint(1, 9)
            out += f.feed(raw[i:i + n])
            i += n
        assert out + f.flush() == expected
    assert whole != b""


def test_progress_filter_orphan_backspaces_do_not_eat_text():
    f = cpt_run.ProgressFilter()
    out = f.feed(b"abc" + BS + b" [7%]" + b"\x08" * 4) + f.feed(b"\x08" * 5 + b"def")
    assert out + f.flush() == b"abcdef"
    assert cpt_run.clean_output(out + f.flush()) == "abcdef"


def test_looping_detects_repeated_question_not_varied_output():
    assert cpt_run.looping(b" Number of modes :  " * 2000)
    assert not cpt_run.looping(b"".join(b"linea %d con texto distinto\n" % i for i in range(3000)))
    assert not cpt_run.looping(b" Number of modes :  " * 5)


def test_large_legitimate_output_is_not_stopped(tmp_path):
    code = ("for i in range(300000):\n"
            "    print('fila', i, 'de salida legitima de CPT con datos', i * 7919 % 1000003)\n"
            "print(' Done!')\n")
    out = cpt_run.run_cpt_batch(Path("x"), Path("."), tmp_path, "0\n", 60,
                                argv=_fake_cpt(tmp_path, code))
    assert "Done!" in out and len(out) > 9_000_000  # mayor que el viejo tope de 5 MB


def test_memory_cap_is_reported_separately(tmp_path, monkeypatch):
    monkeypatch.setattr(cpt_run, "MAX_OUTPUT_BYTES", 100_000)
    code = "for i in range(100000):\n    print('linea', i, 'distinta')\n"
    with pytest.raises(cpt_run.CPTError, match="superó"):
        cpt_run.run_cpt_batch(Path("x"), Path("."), tmp_path, "0\n", 30,
                              argv=_fake_cpt(tmp_path, code))


def test_progress_off_option_only_when_asked():
    on = cpt_run.batch_input(CFG["area"], (1, 5), progress_off=True).splitlines()
    assert on[:2] == ["574", "612"]
    assert cpt_run.batch_input(CFG["area"], (1, 5)).splitlines()[0] == "612"
    assert cpt_run.batch_input(CFG["area"], (1, 5), cpt_run.OUTPUTS_17).splitlines()[0] == "612"


def test_compare_grids_detects_missing_mask_difference(tmp_path):
    a = _field(np.arange(8.0).reshape(2, 2, 2))
    b = a.copy()
    b[0, 0, 0] = np.nan
    pa = cpt.write_cpt(a, tmp_path / "a.txt", "pr", 11, [2, 3, 4])
    pb = cpt.write_cpt(b, tmp_path / "b.txt", "pr", 11, [2, 3, 4])
    ok, msg = cpt_run.compare_grids(pa, pb)
    assert not ok and "faltantes" in msg
    assert cpt_run.compare_grids(pa, pa)[0]
