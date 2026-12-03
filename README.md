# ideam-seasonal

Descarga los pronósticos estacionales (NCEP, DWD, BOM y NMME) y los lleva al formato de
entrada de CPT, verificando longitudes, unidades y acumulación.

## Requisitos

- Python 3.10 o superior
- Cuenta en el [CDS de Copernicus](https://cds.climate.copernicus.eu) con la licencia del
  dataset `seasonal-monthly-single-levels` aceptada
- Archivo `%USERPROFILE%\.cdsapirc` (Windows) o `~/.cdsapirc` con tu token:

  ```
  url: https://cds.climate.copernicus.eu/api
  key: <tu-token>
  ```

## Instalación

Desde la raíz del repositorio:

```
python -m venv venv
venv\Scripts\activate
pip install -e .
```

En Linux/macOS, `source venv/bin/activate`. La activación solo hace falta para los tests o para
correr módulos a mano; `kairos.sh` no la necesita.

## Uso

Un solo comando, desde Git Bash o bash de Linux y desde cualquier carpeta (usa el `venv` del
repositorio):

```
bash kairos.sh
```

Sin opciones: baja del CDS el pronóstico más reciente publicado y el hindcast del mismo mes de
inicio (1993–2016) para Colombia, con NCEP, DWD y BOM, en lluvia y temperatura; verifica cada
archivo y el predictando (Y); y escribe en `data/cpt/` los archivos de entrada de CPT, X
(hindcast) y Z (pronóstico), de cada modelo, su promedio, el NMME y el promedio con el NMME.

### Opciones

Se pueden combinar. Cada una reemplaza el valor de `config/params.yaml` solo en esa corrida.
`bash kairos.sh --help` las lista.

| Opción | Qué hace | Por defecto |
|---|---|---|
| `-r`, `--region` | Zona a descargar: `colombia`, `prueba` (caja pequeña), `global` o un cuadro `N,W,S,E` con longitudes con signo, p. ej. `5,-75,-2,-70` | `colombia` |
| `-m`, `--modelo` | Modelos: `ncep`, `dwd`, `bom`; repetible (`-m ncep -m dwd`) o con comas (`ncep,dwd`). Con más de uno se escribe también el promedio y el NMME | los tres |
| `-v`, `--variable` | `precipitation`, `temperature` o `ambas` | `ambas` |
| `-i`, `--inicio` | Mes de inicio del pronóstico, `AAAA-MM` | el más reciente publicado |
| `-t`, `--temporada` | Leads que forman la temporada, `2-4` o `3` (1 = mes de inicio, de 1 a 6) | `2-4` |
| `-a`, `--anios` | Periodo del hindcast, `AAAA-AAAA`; debe caber en el de todos los modelos | `1993-2016` |
| `-o`, `--salida` | Carpeta de los archivos CPT | `data/cpt` |
| `-f`, `--force` | Vuelve a descargar aunque el archivo ya esté en `data/raw/` | reutiliza la caché |
| `--cpt` | Además corre las corridas de prueba en CPT batch | no corre CPT |
| `--sin-nmme` | No descarga el NMME ni escribe la corrida C | con NMME (si hay más de un modelo) |

Cómo leer `--inicio` y `--temporada`: el lead 1 es el mes de inicio. Con `--inicio 2026-11
--temporada 2-4` la temporada es dic-2026 a feb-2027. Una opción inválida se rechaza antes de
descargar nada.

Ejemplos:

```
bash kairos.sh                                  # Colombia, tres modelos, lluvia y temperatura
bash kairos.sh -m ncep -v precipitation         # un modelo, una variable
bash kairos.sh -m ncep,dwd                      # dos modelos y su promedio
bash kairos.sh --region 5,-75,-2,-70            # cuadro propio (N,W,S,E)
bash kairos.sh -i 2026-10 -t 2-4                # inicio y temporada concretos
bash kairos.sh -a 1995-2015 -o otra/carpeta     # otro hindcast y otra carpeta de salida
bash kairos.sh --cpt                            # además corre CPT
bash kairos.sh --sin-nmme                       # sin la corrida C
bash kairos.sh qc                               # control de calidad de la Fase 2
```

Si algo falla, el comando termina con `ERROR: <motivo>` y código de salida 1, sin dejar
archivos CPT a medias. Con un cuadro propio, las descargas se guardan aparte en `data/raw/`.

### Qué escribe

Por variable, en `data/cpt/`: `X_<modelo>_<variable>_i<AAAAMM>_<región>.txt` y el `Z_…`
equivalente para `ncep`, `dwd`, `bom`, `promedio`, `nmme` y `promedio_nmme` (corrida C), más
`registro_<variable>_i<AAAAMM>_<región>.md` con el comando exacto, el inicio y cómo se eligió,
la temporada, la región, los años del hindcast, el Y usado, los miembros de cada modelo, los
modelos del NMME que entraron y si se convirtieron las longitudes.

- **Pronóstico más reciente:** se busca desde el mes actual y solo se retrocede un mes si el
  CDS responde que aún no está publicado. Cualquier otro error (credenciales, licencia, red)
  detiene la corrida. Con `--inicio` se pide un mes concreto y no se retrocede.
- **Valor mensual:** cuando un modelo tiene varios valores para un mes (inicializaciones de un
  ensamble *lagged* o miembros), es su promedio simple (decisión del cliente); la temporada es
  el promedio de los meses de sus leads. El promedio entre modelos pesa igual a cada uno.
- **Hindcast completo:** debe cubrir todos los años pedidos, sin saltos; si falta alguno el
  comando se detiene y lista los que faltan.
- **NMME (corrida C):** del NMME de la IRI Data Library (sin cuenta) entra cada modelo de
  `nmme.models` que tenga el hindcast completo y el pronóstico de ese inicio. Su media se
  interpola a la rejilla del CDS, y la corrida C es el promedio simple de NCEP, DWD, BOM y NMME.

### Predictando (Y)

Lo entrega el IDEAM en formato CPT de estaciones; su ruta está en `config/params.yaml`
(`predictand`). Antes de escribir X y Z se verifica: formato, longitudes, que haya estaciones
en la región, que cubra los meses de la temporada del hindcast, unidades, que no venga
acumulado y que no supere el 10 % de faltantes. Para verificarlo solo:

```
python -m ideam_seasonal.verify --predictando 11   # 11 = mes de inicio del pronóstico
```

La temperatura todavía no tiene Y: se escriben solo X y Z y el registro lo indica.

### Corridas de prueba en CPT

```
bash kairos.sh --cpt
```

Corre CPT batch (ruta en `config/params.yaml`, `cpt_batch`) por cada variable con Y: corrida A
con cada modelo, B con el promedio, el NMME solo como referencia y C con el promedio con el
NMME. Es PCR con validación cruzada y los modos X de `cpt_batch.x_modes`; el resto es el
`cpt.ini` de la instalación. Son corridas de ingreso: el Goodness Index no es una verificación
de destreza.

Cada una queda en `data/cpt/corridas_cpt/<modelo>_<etiqueta>/` con X, Y y Z, la entrada que
recibió CPT, su salida completa (`cpt_salida.log`), lo que CPT leyó, el pronóstico y las
probabilidades por tercil. Se comprueba que X y Z leídos por CPT sean iguales a los
escritos (CPT 17 no exporta el Z leído: se compara el número de celdas y pronósticos que
informa al abrirlo), que la temporada del Y sea la **suma** de sus meses (el pronóstico queda como total
de la temporada en mm) y que el pronóstico exista en todas las estaciones con probabilidades
que sumen 100 %. El resumen está en `data/cpt/registro_cpt_<etiqueta>.md`.

El comando termina con `ERROR` si CPT no está en `cpt_batch.exe`, si CPT repite su última
pregunta sin fin (`CPT pidió una entrada no prevista…`) o si CPT informa un error propio. En
Linux, `cpt_batch.exe` debe apuntar a `CPT.x` y `cpt_batch.bin_dir` a la carpeta de `cpt.ini`.

Con CPT 18 (Windows) se manda la opción 574 para apagar el medidor de progreso, y la guarda
contra el bucle de preguntas ignora sus cuadros. Ninguna de las dos se ha probado con CPT 17
(Linux): si su medidor tuviera otro formato, una corrida legítima podría cortarse como
«entrada no prevista».

### Región global

```
bash kairos.sh --region global --cpt
```

Funciona con todo el mapa (rejilla 180 × 360 a 1°) y con CPT. Cuesta unos 2 GB de GRIB por
variable en `data/raw/` (unos 4,4 GB las dos, más el NMME), colas del CDS de varios minutos por solicitud, unos
4,5 GB de RAM en el pico y unos 4 minutos de proceso con las descargas en caché. Tenga en
cuenta:

- Sin `area`, el CDS entrega las longitudes en 0–360; se llevan a -180..180 (igual que el
  NMME) y el registro lo anota.
- Los ensambles *lagged* (NCEP, BOM) se leen con `time_dims=(forecastMonth, indexing_time)` y
  DWD con `(forecastMonth, time)`: un arreglo denso (año, miembro, anticipación) sin los huecos
  del producto cartesiano de cfgrib, que a escala global no cabe en memoria. `year` es el año
  del inicio nominal (importa con inicio en enero) y no se guarda la fecha real de cada
  miembro.
- Al abrir cada GRIB se leen sus cabeceras con eccodes (menos de 1 s) y se comprueba que cfgrib
  no descartó mensajes, que las claves miembro/inicio/anticipación son únicas y que
  `forecastMonth` corresponde a `validityDate` (lead 1 = mes de inicio). Si no, el comando se
  detiene con el motivo.
- CHIRPS global no está soportado.

### Control de calidad de la Fase 2

```
bash kairos.sh qc            # usa la caché de data/raw/
bash kairos.sh qc --force    # vuelve a descargar todo
```

Sobre la caja de prueba y el mes de `params.yaml`: descarga NCEP, DWD, BOM y CHIRPS, verifica
longitudes, unidades y acumulación, homogeneiza
(`data/processed/homogeneizado_precipitation_m05_box.nc`, un grupo por fuente; en cada modelo
`pr` guarda todos los miembros y `pr_mensual` el valor mensual) y escribe
`docs/informe_control_calidad.md`. El archivo se lee con `xr.open_dataset(ruta, group="ncep")`;
`lead` 1 es el mes de inicialización. El informe incluye una tabla por anticipación (NCEP,
DWD, BOM, CHIRPS) y otra de la temporada con el NMME de la IRI en el mismo punto (la primera
vez baja sus archivos de la caja de prueba, así que necesita red). Con unidad de tasa, la
tendencia por anticipación se informa pero no hace fallar el chequeo de acumulación.

`run.sh` y `cpt.sh` se mantienen por compatibilidad: equivalen a `kairos.sh qc` y `kairos.sh`.

### Tests

```
python -m pytest
```

Unas 150 pruebas (menos de un minuto), casi todas con datos sintéticos. Las de lectura densa
usan además dos GRIB reales de ~9 KB en `tests/data/` y, si existen, los de `data/raw/` para
comprobar que la guardia de cabeceras no rechaza ninguno. Un arreglo «bomba» (`_Bomb`, en
`tests/test_homogenize.py`) falla si alguna lectura intenta cargar el cubo cartesiano completo.
La prueba contra CPT real se omite si CPT o los archivos de ejemplo no están en la máquina.

## Estructura

```
kairos.sh                 comando único (archivos CPT; `qc` para el control de calidad)
run.sh, cpt.sh            compatibilidad: llaman a kairos.sh
config/params.yaml        región, variables, años, centros, temporada, predictando
src/ideam_seasonal/
  kairos.py               opciones del comando único
  ingest.py               descarga (cdsapi y CHIRPS) y pronóstico más reciente
  nmme.py                 NMME de la IRI Data Library para la corrida C
  common.py               configuración, variables, regiones, nombres de archivo, lectura densa de GRIB
  verify.py               chequeos de GRIB y del Y, informe
  homogenize.py           reducción de ensambles, valor mensual y dataset homogeneizado
  cpt.py                  escritura en formato CPT y registro de corrida
  cpt_run.py              corridas de prueba en CPT batch y validación de lo que lee CPT
tests/                    pruebas (datos sintéticos y GRIB mini reales en tests/data)
docs/                     predictando (Y) del IDEAM
data/                     no se versiona (raw/ descargas, processed/, cpt/)
```

## Créditos y cómo citar

Trabajo para el IDEAM, desarrollado en el TPI 2026-2 de la Universidad Nacional de Colombia por
el **equipo kairos**:

- Nicolas Fuentes Castellar
- Axel Gomez Moreno
- Franklin Peña Camargo
- Mayerly Melo
- Geronimo Navia
- Janpier Sebastian Zuñiga

Si usa este repositorio o parte de él, cítelo e indique que es un trabajo para el IDEAM:

> Equipo kairos: Nicolas Fuentes Castellar, Axel Gomez Moreno, Franklin Peña Camargo, Mayerly
> Melo, Geronimo Navia y Janpier Sebastian Zuñiga (2026). *kairos: preparación de pronósticos
> estacionales para CPT*. Trabajo para el IDEAM, TPI 2026-2, Universidad Nacional de Colombia.
> https://github.com/Axel072/kairos-ideam

## Atribución de los datos

Los pronósticos de NCEP, DWD y BOM se descargan del Climate Data Store de Copernicus, dataset
`seasonal-monthly-single-levels` (DOI [10.24381/cds.68dd14c3](https://doi.org/10.24381/cds.68dd14c3)),
con licencia CC-BY y una licencia adicional para los aportes de centros no europeos. Quien
publique productos hechos con estos datos debe incluir este aviso, con el año que corresponda:

> Contains modified Copernicus Climate Change Service information 2026. Neither the European
> Commission nor ECMWF is responsible for any use that may be made of the Copernicus information
> or data it contains.

El NMME (IRI Data Library) y CHIRPS (Climate Hazards Center, UCSB) son fuentes aparte, con sus
propias condiciones de citación.
