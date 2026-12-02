"""Corridas de prueba en CPT batch (A: cada modelo, B: promedio, C: con NMME) y validación de lo leído."""
from __future__ import annotations

import datetime as dt
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ideam_seasonal.common import Region, open_cpt_stations, read_cpt_grid

# CPT agrega ".txt"
OUTPUTS = {"101": "X_leido_por_cpt", "102": "Y_leido_por_cpt", "542": "Z_leido_por_cpt",
           "511": "pronostico", "501": "probabilidades"}
# CPT 17 (Linux) no exporta el Z leído; su 542 es otra opción
OUTPUTS_17 = {k: v for k, v in OUTPUTS.items() if k != "542"}
RUN_LABEL = {"promedio": "B", "promedio_nmme": "C", "nmme": "NMME"}
MAX_OUTPUT_BYTES = 256_000_000  # solo protege la memoria; el bucle de preguntas se detecta aparte
LOOP_WINDOW = 16_384            # sin entrada, CPT repite la última pregunta sin fin:
LOOP_MAX_PERIOD = 512           # esa ventana final es una misma secuencia corta repetida
GLOBAL_DOMAIN = {"north": 90, "south": -90, "west": -180, "east": 180}


class CPTError(RuntimeError):
    pass


class ProgressFilter:
    r"""Quita el medidor de progreso de CPT (cuadros "\ [12%]" borrados con retrocesos; MBs en global).

    Solo es cuadro si lo siguen retrocesos ("- [5%]" queda intacto). Tiene estado: un cuadro puede
    llegar partido entre lecturas y sus retrocesos huérfanos borrarían un carácter legítimo.
    """
    SPIN = rb"[\x5c/|\-]"  # \x5c = barra invertida
    FRAME = re.compile(SPIN + rb" \[\d+%\]\x08+")
    PARTIAL = re.compile(rb"(?:" + SPIN + rb"(?: (?:\[(?:\d+%?)?)?)?|" + SPIN + rb" \[\d+%\])$")

    def __init__(self):
        self.tail = b""
        self.eat = False  # el cuadro anterior terminó al final de la lectura: sus retrocesos siguen

    def feed(self, chunk: bytes) -> bytes:
        data, self.tail = self.tail + chunk, b""
        if self.eat and data[:1] == b"\x08":
            data = data.lstrip(b"\x08")
        if data:
            self.eat = False
        last = None
        for last in self.FRAME.finditer(data):
            pass
        ends_in_frame = last is not None and last.end() == len(data)
        out = self.FRAME.sub(b"", data)
        if ends_in_frame:
            self.eat = True
        elif (m := self.PARTIAL.search(out)):
            out, self.tail = out[:m.start()], out[m.start():]
        return out

    def flush(self) -> bytes:
        out, self.tail = self.tail, b""
        return out


def looping(buf: bytes | bytearray) -> bool:
    """Los últimos LOOP_WINDOW bytes son una secuencia corta repetida: CPT repite su pregunta."""
    if len(buf) < LOOP_WINDOW:
        return False
    tail = bytes(buf[-LOOP_WINDOW:])
    i = tail.rfind(tail[-32:], 0, len(tail) - 1)
    if i < 0:
        return False
    period = len(tail) - 32 - i
    return period <= LOOP_MAX_PERIOD and tail[period:] == tail[:-period]


@dataclass
class RunResult:
    name: str
    run_dir: Path
    goodness: float | None = None
    n_modes: int | None = None
    checks: dict[str, tuple[bool, str]] = field(default_factory=dict)
    forecast: pd.DataFrame | None = None

    @property
    def ok(self) -> bool:
        return all(ok for ok, _ in self.checks.values())


def run_label(name: str) -> str:
    return RUN_LABEL.get(name, "A")


def batch_input(area: dict | None, x_modes: tuple[int, int],
                outputs: dict[str, str] = OUTPUTS, progress_off: bool = False) -> str:
    """Opciones de menú de CPT (PCR); `outputs` = OUTPUTS_17 para CPT 17.

    `progress_off` (574) solo se comprobó en CPT 18 de Windows: no se manda a CPT 17.
    """
    a = area or GLOBAL_DOMAIN
    dom = [a["north"], a["south"], a["west"], a["east"]]
    steps = [*(["574"] if progress_off else []),  # apaga el medidor de progreso
             "612",                       # PCR
             "1", "X.txt", *dom, *x_modes,  # X, dominio, modos mín./máx.
             "2", "Y.txt", *dom,
             "3", "Z.txt",
             "512",                        # imprime la configuración en el log
             "311",                        # validación cruzada
             "451",                        # pronósticos
             "111"]                        # guardar resultados
    for code, name in outputs.items():
        steps += [code, name]
    steps += ["0", "0"]                    # salir
    return "\n".join(str(s) for s in steps) + "\n"


def clean_output(raw: bytes) -> str:
    """Quita colores ANSI y el texto que CPT borra con retrocesos."""
    txt = re.sub(r"\x1b\[[0-9;]*m", "", raw.decode("latin-1"))
    txt = re.sub(r".\x08", "", txt)
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"[\x00-\x08\x0b-\x1f]", "", txt)


def run_cpt_batch(exe: Path, bin_dir: Path, run_dir: Path, stdin_text: str,
                  timeout_s: float, argv: list[str] | None = None) -> str:
    """`argv` reemplaza el comando (tests)."""
    if argv is None and not exe.exists():
        raise CPTError(f"no se encontró CPT batch en {exe} (config/params.yaml: cpt_batch.exe)")
    env = dict(os.environ, CPT_BIN_DIR=str(bin_dir))
    p = subprocess.Popen(argv or [str(exe)], cwd=run_dir, env=env, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    p.stdin.write(stdin_text.encode())
    p.stdin.close()
    buf, state = bytearray(), {"overflow": False, "huge": False}

    def reader():
        progress = ProgressFilter()
        while chunk := p.stdout.read(65536):
            buf.extend(progress.feed(chunk))
            if looping(buf):
                state["overflow"] = True
                p.kill()
                return
            if len(buf) > MAX_OUTPUT_BYTES:
                state["huge"] = True
                p.kill()
                return
        buf.extend(progress.flush())

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    start = time.monotonic()
    while p.poll() is None and time.monotonic() - start < timeout_s:
        time.sleep(0.2)
    timed_out = p.poll() is None
    if timed_out:
        p.kill()
    t.join(timeout=10)
    out = clean_output(bytes(buf))
    (run_dir / "cpt_salida.log").write_text(out, encoding="utf-8")
    tail = re.sub(r"\s+", " ", out[-400:]).strip()
    if state["overflow"]:
        raise CPTError(f"CPT pidió una entrada no prevista y se detuvo; última pregunta: …{tail[-200:]} "
                       f"(log completo en {run_dir / 'cpt_salida.log'})")
    if state["huge"]:
        raise CPTError(f"la salida de CPT superó {MAX_OUTPUT_BYTES / 1e6:.0f} MB y se detuvo "
                       f"(log en {run_dir / 'cpt_salida.log'})")
    if timed_out:
        raise CPTError(f"CPT no terminó en {timeout_s:g} s (log en {run_dir / 'cpt_salida.log'})")
    if p.returncode != 0:
        raise CPTError(f"CPT terminó con código {p.returncode} (log en {run_dir / 'cpt_salida.log'})")
    if re.search(r"\bERROR\b", out):
        line = next(ln for ln in out.splitlines() if re.search(r"\bERROR\b", ln))
        raise CPTError(f"CPT informó un error: {line.strip()} (log en {run_dir / 'cpt_salida.log'})")
    return out


def cpt_version(exe: Path, bin_dir: Path, run_dir: Path, timeout_s: float = 60) -> int:
    """Versión principal de CPT (17 en Linux, 18 en Windows)."""
    out = run_cpt_batch(exe, bin_dir, run_dir, "0\n", timeout_s)
    m = re.search(r"Version\s+(\d+)\.", out)
    if not m:
        raise CPTError(f"no se reconoce la versión de CPT en {exe}")
    return int(m.group(1))


def forecast_file_read(z: Path, out: str) -> tuple[bool, str]:
    """CPT 17: compara el resumen del 'Forecast File' del log con Z.txt."""
    m = re.search(r"Forecast File\s+Input Data\s+Z\.txt(.*?)Training Data", out, re.S)
    n = re.search(r"Number of forecasts\s+(\d+)", out)
    if not (m and n):
        return False, "el log de CPT no muestra el Z abierto"
    points = re.search(r"Number of gridpoints\s+(\d+)", m.group(1))
    fields = read_cpt_grid(z)
    size = next(iter(fields.values())).size
    got = (int(points.group(1)) if points else -1, int(n.group(1)))
    ok = got == (size, len(fields))
    return ok, (f"CPT 17 abrió Z.txt con {got[0]} celdas y {got[1]} pronóstico(s); "
                f"el archivo tiene {size} y {len(fields)}")


def _label(t: str) -> str:
    """CPT escribe '1994-01/03' cuando la temporada cae en un solo año; aquí '1994-01/1994-03'."""
    m = re.fullmatch(r"(\d{4})-(\d{2})/(\d{2})", t)
    return f"{m[1]}-{m[2]}/{m[1]}-{m[3]}" if m else t


def compare_grids(src: Path, cpt: Path) -> tuple[bool, str]:
    a = {_label(k): v for k, v in read_cpt_grid(src).items()}
    b = {_label(k): v for k, v in read_cpt_grid(cpt).items()}
    if list(a) != list(b):
        return False, f"temporadas distintas: {list(a)[:2]}… vs {list(b)[:2]}…"
    worst = 0.0
    for k in a:
        if a[k].shape != b[k].shape or not (np.allclose(a[k].lat, b[k].lat)
                                            and np.allclose(a[k].lon, b[k].lon)):
            return False, f"{k}: rejilla distinta"
        if not np.array_equal(np.isnan(a[k].values), np.isnan(b[k].values)):
            return False, f"{k}: los faltantes de lo escrito y lo leído por CPT no coinciden"
        worst = max(worst, float(np.nanmax(np.abs(a[k].values - b[k].values))))
    return worst < 1e-6, f"{len(a)} campos, misma rejilla; dif. máx {worst:.1e}"


def _station_rows(path: Path) -> list[tuple[str, list[str], np.ndarray]]:
    ids, rows = [], []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        cells = ln.split("\t")
        if ln.startswith("\t"):
            ids = [c.strip() for c in cells[1:] if c.strip()]
        elif ln[:4].isdigit():
            rows.append((cells[0].strip(), ids, np.array(cells[1:len(ids) + 1], dtype=float)))
    return rows


def compare_predictand(src: Path, cpt: Path, labels: list[str]) -> tuple[bool, str]:
    """CPT arma la temporada sumando los meses del Y (comprobado 2026-11-21).

    `labels`: temporadas esperadas, una por año del hindcast (`cpt.season_label`); el año
    inicial de la etiqueta no es el del hindcast si la temporada empieza el año siguiente.
    """
    y = open_cpt_stations(src)
    rows = [(_label(t), ids, vals) for t, ids, vals in _station_rows(cpt)]
    read = [t for t, _, _ in rows]
    if read != list(labels):
        return False, (f"temporadas de CPT {read[:2]}… no coinciden con las esperadas "
                       f"{list(labels)[:2]}…")
    worst = 0.0
    for t, ids, vals in rows:
        t0, t1 = t.split("/")
        months = pd.date_range(t0, pd.Period(t1).to_timestamp(), freq="MS")
        total = y.sel(time=months, station=ids).sum("time").values
        worst = max(worst, float(np.max(np.abs(total - vals))))
    return worst < 1e-6, (f"{len(rows)} temporadas = suma de los meses del Y mensual; "
                          f"dif. máx {worst:.1e}")


def forecast_table(run_dir: Path) -> pd.DataFrame:
    (t, ids, value), = _station_rows(run_dir / "pronostico.txt")
    probs = _station_rows(run_dir / "probabilidades.txt")
    df = pd.DataFrame({"estacion": ids, "pronostico": value})
    for (_, _, p), cat in zip(probs, ("bajo", "normal", "sobre")):
        df[f"p_{cat}"] = p
    df.attrs["temporada"] = t
    return df


def run_one(name: str, x: Path, y: Path, z: Path, run_dir: Path, batch_cfg: dict,
            region: Region, labels: list[str]) -> RunResult:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    for src, dst in ((x, "X.txt"), (y, "Y.txt"), (z, "Z.txt")):
        shutil.copyfile(src, run_dir / dst)
    exe, bin_dir = Path(batch_cfg["exe"]), Path(batch_cfg["bin_dir"])
    version = cpt_version(exe, bin_dir, run_dir)
    outputs = OUTPUTS if version >= 18 else OUTPUTS_17
    stdin_text = batch_input(region.area, tuple(batch_cfg["x_modes"]), outputs,
                             progress_off=version >= 18)
    (run_dir / "cpt_entrada.txt").write_text(stdin_text, encoding="utf-8")
    out = run_cpt_batch(exe, bin_dir, run_dir, stdin_text, float(batch_cfg.get("timeout_s", 900)))

    res = RunResult(name, run_dir)
    m = re.search(r"Goodness Index:\s+(-?[\d.]+)\s+\(using\s+(\d+)\s+X-modes\)", out)
    if m:
        res.goodness, res.n_modes = float(m.group(1)), int(m.group(2))
    missing = [f"{n}.txt" for n in outputs.values() if not (run_dir / f"{n}.txt").exists()]
    res.checks["salidas"] = (not missing and m is not None and "Done!" in out,
                             "CPT terminó el cálculo y escribió sus salidas" if not missing
                             else f"faltan salidas de CPT: {', '.join(missing)}")
    if missing:
        return res
    res.checks["X leído = origen"] = compare_grids(run_dir / "X.txt", run_dir / "X_leido_por_cpt.txt")
    res.checks["Z leído = origen"] = (
        compare_grids(run_dir / "Z.txt", run_dir / "Z_leido_por_cpt.txt") if "542" in outputs
        else forecast_file_read(run_dir / "Z.txt", out))
    res.checks["Y leído = origen"] = compare_predictand(run_dir / "Y.txt",
                                                       run_dir / "Y_leido_por_cpt.txt", labels)
    res.forecast = forecast_table(run_dir)
    p = res.forecast[["p_bajo", "p_normal", "p_sobre"]].sum(axis=1)
    res.checks["pronóstico coherente"] = (
        bool(np.allclose(p, 100, atol=0.5) and np.isfinite(res.forecast["pronostico"]).all()),
        f"{len(res.forecast)} estaciones con pronóstico; probabilidades suman 100 %")
    return res


def write_log(path: Path, results: list[RunResult], variable: str, tag: str, region: Region,
              batch_cfg: dict, command: str | None) -> Path:
    lines = [f"# Corridas de prueba en CPT: {variable} ({tag})", "",
             "| Campo | Valor |", "|---|---|",
             f"| Fecha | {dt.datetime.now():%Y-%m-%d %H:%M} |",
             *([f"| Comando | `{command}` |"] if command else []),
             f"| CPT | `{batch_cfg['exe']}` (batch) |",
             f"| Método | PCR, validación cruzada; modos X {batch_cfg['x_modes'][0]}–"
             f"{batch_cfg['x_modes'][1]} (los demás ajustes: cpt.ini de la instalación, "
             "impresos en cada cpt_salida.log) |",
             f"| Dominio X e Y | {region.name}: {region.bounds()} |", "",
             "| Corrida | Modelo | Resultado | Goodness Index | Modos X | Carpeta |",
             "|---|---|---|---|---|---|"]
    for r in results:
        kind = run_label(r.name)
        good = f"{r.goodness:.3f}" if r.goodness is not None else "—"
        lines.append(f"| {kind} | {r.name} | {'OK' if r.ok else 'FALLA'} | {good} | "
                     f"{r.n_modes or '—'} | `{r.run_dir.name}` |")
    for r in results:
        lines += ["", f"## {r.name}", ""]
        lines += [f"- [{'OK' if ok else 'FALLA'}] {k}: {msg}" for k, (ok, msg) in r.checks.items()]
        if r.forecast is not None:
            f = r.forecast
            lines += ["", f"Pronóstico {f.attrs['temporada']} (total de la temporada en las "
                          "unidades del Y, y probabilidad por tercil en %):", "",
                      "| Estación | Pronóstico | Bajo lo normal | Normal | Sobre lo normal |",
                      "|---|---|---|---|---|"]
            lines += [f"| {row.estacion} | {row.pronostico:.1f} | {row.p_bajo:.0f} | "
                      f"{row.p_normal:.0f} | {row.p_sobre:.0f} |" for row in f.itertuples()]
    lines += ["", "Habilidad: el Goodness Index es solo informativo; la verificación de "
                  "destreza queda fuera del alcance (corridas de prueba de ingreso)."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_all(files: dict[str, dict[str, Path]], y: Path, out_dir: Path, variable: str, tag: str,
            region: Region, batch_cfg: dict, labels: list[str],
            command: str | None = None) -> tuple[list[RunResult], Path]:
    results = []
    base = out_dir / "corridas_cpt"
    for name, xz in files.items():
        print(f"[cpt] corrida {run_label(name)}: {name}")
        r = run_one(name, xz["X"], y, xz["Z"], base / f"{name}_{tag}", batch_cfg, region, labels)
        for k, (ok, msg) in r.checks.items():
            print(f"  [{'OK' if ok else 'FALLA'}] {k}: {msg}")
        results.append(r)
    log = write_log(out_dir / f"registro_cpt_{tag}.md", results, variable, tag, region,
                    batch_cfg, command)
    return results, log
