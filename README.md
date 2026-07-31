# camara

Scripts en Python para monitorear cámaras IMOU en vivo: detección de personas, detección/conteo de vehículos y lectura de placas (ALPR) con alertas por lista negra.

Usa el stream HLS en vivo de la API abierta de IMOU (Easy4IP / IMOU Life), [YOLOv8](https://github.com/ultralytics/ultralytics) para detección de objetos y [fast-alpr](https://github.com/ankandrew/fast-alpr) para lectura de placas.

## Scripts

- **`camara.py`** — detecta presencia de personas en todas las cámaras configuradas (en paralelo, un hilo por cámara). Imprime cuándo aparece y desaparece una persona.
- **`carros.py`** — detecta y cuenta vehículos (carro, moto, autobús, camión) en la primera cámara configurada, e intenta leer la placa de cada uno.
- **`placas.py`** — lee placas en todas las cámaras y las compara contra una lista negra (`BLACKLIST` en el propio archivo), imprimiendo una alerta si hay coincidencia.

Cada script abre una ventana con `cv2.imshow` por cámara; cierra con `q`.

## Instalación

```bash
pip install -r requirements.txt
```

`fast-alpr` instala `opencv-python-headless` como dependencia, lo cual pisa a `opencv-python` y rompe `cv2.imshow`. Si reinstalas todo desde cero, al final corre:

```bash
pip uninstall -y opencv-python-headless opencv-python && pip install opencv-python
```

El modelo `yolov8n.pt` se descarga automáticamente la primera vez que se ejecuta cualquier script (vía `ultralytics`).

## Configuración

Copia `.env.example` a `.env` y llena tus credenciales:

```bash
cp .env.example .env
```

| Variable | Descripción |
|---|---|
| `IMOU_APP_ID` | App ID de tu app en el [portal abierto de IMOU](https://open.imoulife.com/) |
| `IMOU_APP_SECRET` | App Secret de la misma app |
| `IMOU_APP_NAME` | Nombre de la app (informativo) |
| `IMOU_API_HOST` | Host de la API (por defecto `https://openapi-sg.easy4ip.com`, cambia según la región de tu cuenta) |
| `IMOU_DEVICES` | Lista JSON de tus cámaras: `[{"id": "...", "channel": "0", "name": "Camara 1"}, ...]`. El `id` es el device ID que ves en la app IMOU Life / el portal de desarrolladores. |

## Uso

```bash
python camara.py    # detección de personas
python carros.py    # conteo de vehículos + placas
python placas.py    # lectura de placas + lista negra
```

Para la lista negra de `placas.py`, edita el set `BLACKLIST` dentro del archivo con las placas reales a vigilar (los valores por defecto son solo ejemplos).
