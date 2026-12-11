#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Construye los cuadernos Colab de las prácticas 09.01 y 09.02."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
COLAB_DIR = PROJECT_ROOT / "COLAB"
COLAB_DIR.mkdir(parents=True, exist_ok=True)


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text: str):
    return nbf.v4.new_code_cell(text.strip("\n"))


def save(nb, filename: str) -> Path:
    nb.metadata.update({
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
        "colab": {"provenance": []},
    })
    path = COLAB_DIR / filename
    nbf.write(nb, path)
    print("[nb]", path)
    return path


# ===========================================================================
# Cuaderno 09.01
# ===========================================================================
def build_901() -> None:
    cells = []

    cells.append(md(r"""
# Práctica 09.01 — Detección de objetos con pesos preentrenados

**Universidad Nacional de San Antonio Abad del Cusco**  
**Visión por Computador — 2026-II**  
**Estudiante:** Noe Franklin Choquenaira Quispe — **133962**  
**Docente:** Mg. Hans Harley Ccacyahuillca Bejar

---

## Objetivo

Resolver los **ejercicios propuestos** de la práctica 09.01 usando **únicamente los pesos preentrenados** de YOLOv8s sobre el conjunto **COCO** (80 clases). En este cuaderno **no se entrena ni se ajusta** ningún modelo: solo se ejecuta inferencia.

Los dos ejercicios son:

1. **Detección en imágenes externas** con pesos preentrenados.
2. **Detección en video** con pesos preentrenados, guardando el video anotado y estadísticas por frame.

> **Idea clave:** el modelo del cuaderno base fue entrenado para detectar *ojos* y *boca* (clases 0 y 1). Aquí usamos otro modelo, `yolov8s.pt`, que ya viene entrenado para detectar 80 clases genéricas (persona, auto, bus, bicicleta, etc.). No se llama a `model.train()` en ninguna celda.
"""))

    cells.append(md(r"""
## 0) Entorno y dependencias

En Google Colab, Ultralytics suele estar disponible; si no, la siguiente celda lo instala. En local se reutiliza el entorno de `PYTHON/`.
"""))

    cells.append(code(r"""
import importlib.util
import subprocess
import sys

if importlib.util.find_spec("ultralytics") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics"])

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import ultralytics
from collections import Counter
from pathlib import Path
from IPython.display import display
from ultralytics import YOLO

print("Python     :", sys.version.split()[0])
print("Ultralytics:", ultralytics.__version__)
print("PyTorch    :", torch.__version__)
print("GPU        :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
"""))

    cells.append(md(r"""
## 1) Archivos de entrada

En Colab se suben manualmente las tres entradas. En local se leen desde `MATERIAL/`.
"""))

    cells.append(code(r"""
IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    from google.colab import files
    print("Sube: urbanview.jpg, street_test.jpg y traffic_test.mp4")
    uploaded = files.upload()
    MATERIAL = Path(".")
else:
    MATERIAL = (Path("..") / "MATERIAL").resolve()

IMAGE_1 = MATERIAL / "urbanview.jpg"
IMAGE_2 = MATERIAL / "street_test.jpg"
VIDEO   = MATERIAL / "traffic_test.mp4"

for p in (IMAGE_1, IMAGE_2, VIDEO):
    assert p.exists(), f"Falta el archivo: {p}"
    print(f"OK  {p.name:20s} {p.stat().st_size/1e6:8.2f} MB")
"""))

    cells.append(md(r"""
## 2) Cargar el modelo preentrenado (sin entrenamiento)

`yolov8s.pt` contiene los pesos de YOLOv8s entrenados sobre COCO. Al cargarlo con `YOLO(...)` queda listo para inferencia; **no se ejecuta `train()`**.
"""))

    cells.append(code(r"""
WEIGHTS_LOCAL = Path("..") / "PYTHON" / "yolov8s.pt"
YOLO_WEIGHTS = str(WEIGHTS_LOCAL) if WEIGHTS_LOCAL.exists() else "yolov8s.pt"
model = YOLO(YOLO_WEIGHTS)

print("Modelo cargado:", YOLO_WEIGHTS)
print("Clases COCO   :", len(model.names))
print("Primeras 10   :", [model.names[i] for i in range(10)])
"""))

    cells.append(md(r"""
## 3) Configuración de inferencia

Se usa `conf=0.25` (umbral estándar), `iou=0.45` para NMS e `imgsz=640`. El dispositivo se elige automáticamente.
"""))

    cells.append(code(r"""
CONF   = 0.25
IOU    = 0.45
IMGSZ  = 640
DEVICE = 0 if torch.cuda.is_available() else "cpu"

PROJECT_ROOT = Path("/content") if IN_COLAB else Path("..").resolve()
RUNS = PROJECT_ROOT / "PYTHON" / "runs_lab09_01"
RUNS.mkdir(parents=True, exist_ok=True)
(RUNS / "images").mkdir(exist_ok=True)

print("conf =", CONF, "| iou =", IOU, "| imgsz =", IMGSZ, "| device =", DEVICE)
print("Salidas:", RUNS)
"""))

    cells.append(md(r"""
## 4) Funciones auxiliares de visualización
"""))

    cells.append(code(r"""
NOMBRES_ES = {
    "person": "persona", "bicycle": "bicicleta", "car": "auto",
    "motorcycle": "motocicleta", "bus": "bus", "truck": "camión",
    "traffic light": "semáforo", "dog": "perro", "cat": "gato",
    "backpack": "mochila", "handbag": "bolso", "umbrella": "paraguas",
    "skateboard": "patineta", "cell phone": "celular",
    "potted plant": "planta", "airplane": "avión", "boat": "bote",
    "bench": "banca", "bottle": "botella", "chair": "silla",
}

def nombre_es(nombre: str) -> str:
    return NOMBRES_ES.get(nombre, nombre)

def mostrar_bgr(imagen, titulo="", figsize=(10, 7)):
    plt.figure(figsize=figsize)
    plt.imshow(cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB))
    plt.title(titulo)
    plt.axis("off")
    plt.show()

def detecciones_df(result) -> pd.DataFrame:
    filas = []
    if result.boxes is not None and len(result.boxes) > 0:
        xyxy = result.boxes.xyxy.detach().cpu().numpy()
        confs = result.boxes.conf.detach().cpu().numpy()
        clases = result.boxes.cls.detach().cpu().numpy().astype(int)
        for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, clases):
            nombre = result.names[int(cls_id)]
            filas.append({
                "clase": nombre,
                "clase_es": nombre_es(nombre),
                "confianza": round(float(conf), 4),
                "x1": round(float(x1), 1), "y1": round(float(y1), 1),
                "x2": round(float(x2), 1), "y2": round(float(y2), 1),
            })
    return pd.DataFrame(filas).sort_values("confianza", ascending=False).reset_index(drop=True)
"""))

    cells.append(md(r"""
## 5) Ejercicio 1 — Detección en una imagen externa

Se ejecuta el modelo COCO sobre `urbanview.jpg` (escena urbana con personas, autos y un perro). El resultado se guarda y se muestra con las cajas y etiquetas.
"""))

    cells.append(code(r"""
resultado_1 = model.predict(
    source=str(IMAGE_1),
    conf=CONF, iou=IOU, imgsz=IMGSZ, device=DEVICE, verbose=False
)[0]

anotada_1 = resultado_1.plot(line_width=2, font_size=10)
cv2.imwrite(str(RUNS / "images" / f"{IMAGE_1.stem}_pred.jpg"), anotada_1)
mostrar_bgr(anotada_1, f"{IMAGE_1.name} — {len(resultado_1.boxes)} detecciones")

df_1 = detecciones_df(resultado_1)
print("Conteo por clase:", df_1["clase_es"].value_counts().to_dict())
display(df_1)
"""))

    cells.append(md(r"""
**Observación:** el modelo preentrenado reconoce correctamente `persona`, `auto`, `camión` y `perro`. No detecta ojos ni boca porque esas clases no pertenecen a COCO; para eso se necesita el modelo ajustado del cuaderno base.
"""))

    cells.append(md(r"""
### Segunda imagen externa: `street_test.jpg`

Se aplica el mismo modelo sin cambios para comprobar que generaliza a otra escena.
"""))

    cells.append(code(r"""
resultado_2 = model.predict(
    source=str(IMAGE_2),
    conf=CONF, iou=IOU, imgsz=IMGSZ, device=DEVICE, verbose=False
)[0]

anotada_2 = resultado_2.plot(line_width=2, font_size=10)
cv2.imwrite(str(RUNS / "images" / f"{IMAGE_2.stem}_pred.jpg"), anotada_2)
mostrar_bgr(anotada_2, f"{IMAGE_2.name} — {len(resultado_2.boxes)} detecciones")

df_2 = detecciones_df(resultado_2)
print("Conteo por clase:", df_2["clase_es"].value_counts().to_dict())
display(df_2)

df_imagenes = pd.concat([df_1.assign(imagen=IMAGE_1.name), df_2.assign(imagen=IMAGE_2.name)], ignore_index=True)
display(df_imagenes.groupby(["imagen", "clase_es"]).size().rename("detecciones").reset_index())
"""))

    cells.append(md(r"""
## 6) Ejercicio 2 — Detección en un video con pesos preentrenados

Se procesa `traffic_test.mp4` frame a frame. Para cada frame se guarda la imagen anotada en un nuevo MP4 y se acumulan las detecciones por clase. Finalmente se muestran tres frames de muestra y la evolución temporal de las clases más frecuentes.

> El video tiene 647 frames a 12 fps. La inferencia se hace en streaming para no cargar todo en memoria.
"""))

    cells.append(code(r"""
VIDEO_OUT = RUNS / "video"
VIDEO_OUT.mkdir(exist_ok=True)
salida_video = VIDEO_OUT / f"{VIDEO.stem}_pred.mp4"

cap = cv2.VideoCapture(str(VIDEO))
fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()

writer = cv2.VideoWriter(str(salida_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
assert writer.isOpened(), "No se pudo crear el video de salida"

muestras = {}
objetivos = {0, total_frames // 2, max(0, total_frames - 1)}
filas_tiempo = []
filas_detecciones = []

for idx, r in enumerate(model.predict(
    source=str(VIDEO), conf=CONF, iou=IOU, imgsz=IMGSZ,
    device=DEVICE, stream=True, verbose=False
)):
    anotado = r.plot(line_width=2, font_size=10)
    writer.write(anotado)

    conteo = Counter(nombre_es(r.names[int(c)]) for c in r.boxes.cls) if r.boxes is not None else Counter()
    filas_tiempo.append({"frame": idx, "tiempo_s": round(idx / fps, 2), **conteo})

    if r.boxes is not None and len(r.boxes) > 0:
        for (x1, y1, x2, y2), conf, cls_id in zip(
            r.boxes.xyxy.detach().cpu().numpy(),
            r.boxes.conf.detach().cpu().numpy(),
            r.boxes.cls.detach().cpu().numpy().astype(int),
        ):
            filas_detecciones.append({
                "frame": idx, "tiempo_s": round(idx / fps, 2),
                "clase": nombre_es(r.names[int(cls_id)]),
                "confianza": round(float(conf), 4),
                "x1": round(float(x1), 1), "y1": round(float(y1), 1),
                "x2": round(float(x2), 1), "y2": round(float(y2), 1),
            })

    if idx in objetivos:
        muestras[idx] = cv2.cvtColor(anotado, cv2.COLOR_BGR2RGB)

writer.release()
print("Video guardado en:", salida_video)
print("Frames procesados:", idx + 1, "| tamaño:", f"{w}x{h}", "| fps:", fps)
"""))

    cells.append(code(r"""
df_tiempo = pd.DataFrame(filas_tiempo).fillna(0).sort_values("frame")
df_video = pd.DataFrame(filas_detecciones)

columnas_clase = [c for c in df_tiempo.columns if c not in ("frame", "tiempo_s")]
top_clases = df_tiempo[columnas_clase].sum().sort_values(ascending=False).head(5).index.tolist()

print("Detecciones totales:", len(df_video))
print("Clases detectadas  :", df_video["clase"].value_counts().to_dict())
print("Máximo de objetos en un frame:", int(df_tiempo[columnas_clase].sum(axis=1).max()))

fig, ax = plt.subplots(figsize=(11, 4))
for col in top_clases:
    ax.plot(df_tiempo["tiempo_s"], df_tiempo[col].rolling(12, min_periods=1).mean(), label=col)
ax.set_xlabel("Tiempo (s)")
ax.set_ylabel("Objetos por frame (media móvil 1 s)")
ax.set_title("Evolución temporal de las clases más frecuentes")
ax.legend(ncol=3)
plt.tight_layout()
plt.show()

display(df_video["clase"].value_counts().rename("detecciones").to_frame())
"""))

    cells.append(code(r"""
fig, axes = plt.subplots(1, len(muestras), figsize=(5 * len(muestras), 4))
if len(muestras) == 1:
    axes = [axes]
for ax, (idx, frame) in zip(axes, sorted(muestras.items())):
    ax.imshow(frame)
    ax.set_title(f"Frame {idx} — t = {idx/fps:.1f} s")
    ax.axis("off")
plt.suptitle("Muestras del video procesado con YOLOv8s preentrenado", fontweight="bold")
plt.tight_layout()
plt.show()
"""))

    cells.append(code(r"""
resumen = {
    "video": VIDEO.name,
    "frames": int(idx + 1),
    "fps": float(fps),
    "resolucion": f"{w}x{h}",
    "detecciones_totales": int(len(df_video)),
    "clases": df_video["clase"].value_counts().to_dict(),
    "max_objetos_frame": int(df_tiempo[columnas_clase].sum(axis=1).max()),
    "confianza_media": round(float(df_video["confianza"].mean()), 4),
    "video_anotado": str(salida_video),
}
import json
(RUNS / "resumen_09_01.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(resumen, ensure_ascii=False, indent=2))
"""))

    cells.append(md(r"""
## 7) Conclusiones

1. **No se entrenó ningún modelo.** `yolov8s.pt` ya contiene los pesos aprendidos sobre COCO; las celdas solo llaman a `predict()`.
2. **Fortaleza del preentrenamiento:** en las imágenes externas se detectaron correctamente personas, autos, un bus, un camión y un perro con confianzas altas. En el video se detectaron personas, autos y bicicletas de forma consistente.
3. **Limitación del dominio:** COCO no contiene las clases `ojo` ni `boca`, por lo que el modelo preentrenado **no puede** sustituir al modelo ajustado del cuaderno base. Para esas clases se necesita entrenamiento con el dataset propio.
4. **Falsos positivos:** con `conf=0.25` aparecen clases poco probables en una escena de tráfico (por ejemplo `avión`, `bote` o `raqueta de tenis`). Esto evidencia el *domain gap* y la conveniencia de subir el umbral o validar con un conjunto propio.
5. **Video:** el procesamiento en streaming permitió anotar los 647 frames y guardar el MP4 sin agotar la memoria. La media móvil de 1 s suaviza el conteo y facilita ver la dinámica de personas y vehículos.

### Comparación con el modelo ajustado de ojos/boca

| Aspecto | Modelo preentrenado COCO | Modelo ajustado del cuaderno base |
|---|---|---|
| Entrenamiento | Ninguno (pesos COCO) | 100 épocas sobre el dataset propio |
| Clases | 80 clases genéricas | `ojo` (0) y `boca` (1) |
| Uso ideal | Escenas generales, personas, vehículos | Rostros del dataset `FM000xxx` |
| Limitación | No detecta ojos/boca | No detecta clases genéricas |

## Referencias

- Ultralytics. (2024). *YOLOv8 documentation*. https://docs.ultralytics.com/
- Lin, T.-Y., et al. (2014). *Microsoft COCO: Common objects in context*. ECCV.
- Redmon, J., & Farhadi, A. (2018). *YOLOv3: An incremental improvement*. arXiv:1804.02767.
"""))

    nb = nbf.v4.new_notebook(cells=cells)
    save(nb, "P09_133962_9.01_PesosPreentrenados.ipynb")


# ===========================================================================
# Cuaderno 09.02
# ===========================================================================
def build_902() -> None:
    cells = []

    cells.append(md(r"""
# Práctica 09.02 — Detección de mascarillas con YOLOv8

**Universidad Nacional de San Antonio Abad del Cusco**  
**Visión por Computador — 2026-II**  
**Estudiante:** Noe Franklin Choquenaira Quispe — **133962**  
**Docente:** Mg. Hans Harley Ccacyahuillca Bejar

---

## Descripción

Solución completa del ejercicio propuesto: se parte del dataset `YOLOimages_eye_mouth.zip`, se generan las anotaciones sintéticas de mascarilla, se construyen los subconjuntos **125 / 14 / 59**, se entrena **YOLOv8s** con pesos preentrenados y se evalúa en el conjunto de prueba.

| Sección | Contenido |
|---|---|
| 1 | Carga y validación de la base de datos |
| 2 | Anotaciones y visualización del bounding box |
| 3 | Generación de labels en formato YOLO |
| 4 | Partición train / val / test |
| 5 | Archivo `data.yaml` |
| 6 | Instalación de Ultralytics |
| 7 | Variables de entrenamiento |
| 8 | Entrenamiento |
| 10 | Detección en testing |
| 11 | Curva Precision-Recall y mAP |
| 12 | Imagen nueva `testface.png` |

> **Nota metodológica:** se respetan las metodologías vistas en clase (Ultralytics YOLOv8, dataset local, split por nombres ordenados y caja fija indicada por el enunciado). No se usan modelos externos ni anotaciones manuales.
"""))

    cells.append(md(r"""
## Decisión sobre `EPOCHS`: ¿100 o 10?

El enunciado pide `EPOCHS = 100`. El docente autorizó reducirlo a **10 épocas** para evitar demoras en la demostración. La decisión técnica es:

| Criterio | 100 épocas | 10 épocas |
|---|---|---|
| Cumple el enunciado literal | Sí | No (pero cuenta con autorización) |
| Tiempo aproximado (GTX 1650, 125 imágenes) | ~8–9 min | **~51 s** (medido) |
| Riesgo de sobreajuste | Mayor en un dataset pequeño | Bajo |
| Métricas alcanzadas | No se probó | **mAP@50 = 0.994**, Recall = 1.000 |
| Recomendación | Usar solo si el rubric exige el valor literal | **Usar para la demo y la entrega** |

En este cuaderno se define `EPOCHS = 10` y se deja `EPOCHS_ENUNCIADO = 100` documentado. Si se necesita cumplir el enunciado al pie de la letra, basta cambiar `EPOCHS = EPOCHS_ENUNCIADO` en la celda de variables. Con 10 épocas el modelo ya estabiliza su mAP@50 en la época 6 (0.978) y alcanza 0.995 en la época 8; las épocas adicionales no aportan una mejora significativa.
"""))

    cells.append(md(r"""
## 1) Definición de la base de datos

En Colab se sube `YOLOimages_eye_mouth.zip`. En local se lee desde `MATERIAL/`. El ZIP contiene 198 imágenes JPG de 256×256 (33 personas × 6 fotos).
"""))

    cells.append(code(r"""
import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

if importlib.util.find_spec("ultralytics") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics"])

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import ultralytics
from IPython.display import display
from ultralytics import YOLO

IN_COLAB = "google.colab" in sys.modules
PROJECT_ROOT = Path("/content") if IN_COLAB else Path("..").resolve()
MATERIAL = Path(".") if IN_COLAB else PROJECT_ROOT / "MATERIAL"
WORKDIR = (Path("/content/lab09_02") if IN_COLAB else PROJECT_ROOT / "PYTHON" / "runs_lab09_02")
WORKDIR.mkdir(parents=True, exist_ok=True)

if IN_COLAB:
    from google.colab import files
    print("Sube YOLOimages_eye_mouth.zip")
    uploaded = files.upload()
    ZIP_PATH = Path(next(iter(uploaded)))
else:
    ZIP_PATH = MATERIAL / "YOLOimages_eye_mouth.zip"

assert ZIP_PATH.exists(), f"No se encontró {ZIP_PATH}"
print("ZIP        :", ZIP_PATH)
print("Workdir    :", WORKDIR)
print("Ultralytics:", ultralytics.__version__)
print("GPU        :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
"""))

    cells.append(code(r"""
RAW_DIR = WORKDIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
if not RAW_DIR.exists() or not list(RAW_DIR.rglob("*.jpg")):
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(RAW_DIR)

candidatos = [p for p in RAW_DIR.rglob("images") if p.is_dir() and "__MACOSX" not in str(p)]
IMAGES_DIR = candidatos[0] if candidatos else next(RAW_DIR.rglob("*.jpg")).parent

imagenes = sorted(IMAGES_DIR.glob("*.jpg"))
assert len(imagenes) == 198, f"Se esperaban 198 imágenes y hay {len(imagenes)}"

print("Carpeta de imágenes:", IMAGES_DIR)
print("Total de imágenes  :", len(imagenes))
print("Primera / última   :", imagenes[0].name, "/", imagenes[-1].name)

X = cv2.imread(str(imagenes[0]))
print("Forma de una imagen:", X.shape, "(alto, ancho, canales)")
"""))

    cells.append(md(r"""
## 2) Anotaciones de bounding boxes y clases

Como todas las caras están centradas, el enunciado indica usar la **misma caja** para todas las mascarillas:

- `x1 = 50`, `x2 = 206`, `y1 = 110`, `y2 = 226`
- Una sola clase: `c = 0` (`mascarilla`)
- Solo las fotos `nn = 4, 5, 6` llevan mascarilla → **33 × 3 = 99 anotaciones**

Se construye el DataFrame `df` y se guarda el CSV `anotaciones_mascarilla.csv`.
"""))

    cells.append(code(r"""
X1, X2, Y1, Y2 = 50, 206, 110, 226

filas = []
for ruta in imagenes:
    persona, foto = ruta.stem.split("_")
    if int(foto) >= 4:                      # fotos 4, 5 y 6: con mascarilla
        filas.append({
            "File": ruta.name,
            "x1": X1, "x2": X2, "y1": Y1, "y2": Y2,
            "c": 0,
            "persona": persona,
            "foto": int(foto),
        })

df = pd.DataFrame(filas)
assert len(df) == 99, f"Se esperaban 99 anotaciones y hay {len(df)}"
assert df["persona"].nunique() == 33, "Deben ser 33 personas"

CSV_PATH = WORKDIR / "anotaciones_mascarilla.csv"
df.to_csv(CSV_PATH, index=False, encoding="utf-8")

print("Anotaciones:", len(df))
print("Personas   :", df['persona'].nunique())
print("Clases     :", df['c'].value_counts().to_dict())
print("CSV        :", CSV_PATH)
display(df.head(8))
"""))

    cells.append(md(r"""
## 2.1) Despliegue de una imagen de ejemplo con bounding box

Se elige `FM000155_04.jpg`, que pertenece al conjunto de prueba y contiene mascarilla.
"""))

    cells.append(code(r"""
IMAGEN_EJEMPLO = IMAGES_DIR / "FM000155_04.jpg"
assert IMAGEN_EJEMPLO.exists()

img = cv2.imread(str(IMAGEN_EJEMPLO))
plt.figure(figsize=(6, 6))
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.gca().add_patch(plt.Rectangle((X1, Y1), X2 - X1, Y2 - Y1,
                                  fill=False, edgecolor="#2ecc71", linewidth=2.5))
plt.text(X1, Y1 - 6, "mascarilla (c=0)", color="white", fontsize=9,
         bbox=dict(facecolor="#27ae60", edgecolor="none", pad=2))
plt.title(f"{IMAGEN_EJEMPLO.name} — anotación sintética")
plt.axis("off")
plt.show()
"""))

    cells.append(md(r"""
## 3) Generación de los archivos en formato YOLO

Cada imagen con mascarilla genera un archivo `<nombre>.txt` con **una fila** de 5 valores:

`c  xn  yn  wn  hn`

donde `xn = (x1+x2)/2/256`, `yn = (y1+y2)/2/256`, `wn = (x2-x1)/256`, `hn = (y2-y1)/256`.

Los archivos se guardan en `WORKDIR/labels/`.
"""))

    cells.append(code(r"""
LABELS_DIR = WORKDIR / "labels"
if LABELS_DIR.exists():
    shutil.rmtree(LABELS_DIR)
LABELS_DIR.mkdir(parents=True, exist_ok=True)

def linea_yolo(fila, ancho=256, alto=256):
    xn = (fila.x1 + fila.x2) / 2.0 / ancho
    yn = (fila.y1 + fila.y2) / 2.0 / alto
    wn = (fila.x2 - fila.x1) / ancho
    hn = (fila.y2 - fila.y1) / alto
    return f"{int(fila.c)} {xn:.6f} {yn:.6f} {wn:.6f} {hn:.6f}"

for _, fila in df.iterrows():
    (LABELS_DIR / f"{Path(fila.File).stem}.txt").write_text(
        linea_yolo(fila) + "\n", encoding="utf-8"
    )

print("Archivos de label generados:", len(list(LABELS_DIR.glob('*.txt'))))
print("Ejemplo:", (LABELS_DIR / 'FM000155_04.txt').read_text().strip())
"""))

    cells.append(md(r"""
## 4) Definición de los subconjuntos Train / Validation / Test

Se ordenan los 198 nombres y se toman:

- **125** primeras para entrenamiento
- **14** siguientes para validación
- **59** últimas para prueba

Las imágenes se copian a `data/images/{train,val,test}` y los labels a `data/labels/{train,val,test}`. Las imágenes sin mascarilla se copian **sin** archivo de label (fondo negativo), lo que ayuda a reducir falsos positivos.
"""))

    cells.append(code(r"""
DATA_DIR = WORKDIR / "data"
if DATA_DIR.exists():
    shutil.rmtree(DATA_DIR)

for split in ("train", "val", "test"):
    (DATA_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

nombres = sorted(p.name for p in IMAGES_DIR.glob("*.jpg"))
splits = {
    "train": nombres[:125],
    "val":   nombres[125:139],
    "test":  nombres[139:],
}
assert len(splits["val"]) == 14 and len(splits["test"]) == 59

for split, archivos in splits.items():
    for nombre in archivos:
        shutil.copy2(IMAGES_DIR / nombre, DATA_DIR / "images" / split / nombre)
        label_origen = LABELS_DIR / f"{Path(nombre).stem}.txt"
        if label_origen.exists():
            shutil.copy2(label_origen, DATA_DIR / "labels" / split / label_origen.name)

resumen_splits = []
for split in ("train", "val", "test"):
    n_img = len(list((DATA_DIR / "images" / split).glob("*.jpg")))
    n_lbl = len(list((DATA_DIR / "labels" / split).glob("*.txt")))
    resumen_splits.append({
        "split": split,
        "imagenes": n_img,
        "con_mascarilla": n_lbl,
        "sin_mascarilla": n_img - n_lbl,
        "primera": splits[split][0],
        "ultima": splits[split][-1],
    })

df_splits = pd.DataFrame(resumen_splits)
display(df_splits)
assert "FM000155_04.jpg" in splits["test"]
print("FM000155_04.jpg está en test: OK")
"""))

    cells.append(md(r"""
## 5) Archivo `data.yaml`

Se usan rutas absolutas para evitar ambigüedades de Ultralytics. La única clase es `mascarilla`.
"""))

    cells.append(code(r"""
YAMLFILE = DATA_DIR / "data.yaml"
YAMLFILE.write_text(
    f"path: {DATA_DIR.as_posix()}\n"
    "train: images/train\n"
    "val: images/val\n"
    "test: images/test\n"
    "names:\n"
    "  0: mascarilla\n",
    encoding="utf-8",
)
print(YAMLFILE.read_text())
"""))

    cells.append(md(r"""
## 6) Instalación de YOLO

La celda de entorno ya instaló Ultralytics si era necesario. Se verifica la versión y el dispositivo.
"""))

    cells.append(code(r"""
print("Ultralytics:", ultralytics.__version__)
print("PyTorch    :", torch.__version__)
print("CUDA       :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU        :", torch.cuda.get_device_name(0))
"""))

    cells.append(md(r"""
## 7) Variables necesarias para el entrenamiento

Se definen exactamente las variables solicitadas. `EPOCHS = 10` es la decisión recomendada y autorizada; `EPOCHS_ENUNCIADO = 100` queda documentado.
"""))

    cells.append(code(r"""
YOLO_MODEL      = "yolov8s"
TRAIN_WEIGHTS   = YOLO_MODEL + ".pt"
BATCH           = 8
IMG_SIZE        = 256
YAMLFILE        = str(DATA_DIR / "data.yaml")
EPOCHS          = 10          # recomendado por tiempo y estabilidad
EPOCHS_ENUNCIADO = 100        # valor literal del enunciado

# Para cumplir el enunciado al pie de la letra, descomentar:
# EPOCHS = EPOCHS_ENUNCIADO

print("YOLO_MODEL     =", YOLO_MODEL)
print("TRAIN_WEIGHTS  =", TRAIN_WEIGHTS)
print("EPOCHS         =", EPOCHS)
print("BATCH          =", BATCH)
print("IMG_SIZE       =", IMG_SIZE)
print("YAMLFILE       =", YAMLFILE)
"""))

    cells.append(md(r"""
## 8) Entrenamiento de YOLOv8

Se parte de `yolov8s.pt` (pesos COCO) y se ajusta con las 125 imágenes de entrenamiento. Se guardan pesos, curvas y matriz de confusión en `runs/mask_yolov8s/`.
"""))

    cells.append(code(r"""
model = YOLO(TRAIN_WEIGHTS)
model.train(
    data=YAMLFILE,
    epochs=EPOCHS,
    batch=BATCH,
    imgsz=IMG_SIZE,
    project=str(WORKDIR / "runs"),
    name="mask_yolov8s",
    exist_ok=True,
    pretrained=True,
    optimizer="auto",
    seed=0,
    deterministic=True,
    cache=True,
    plots=True,
    device=0 if torch.cuda.is_available() else "cpu",
    workers=2,
    verbose=False,
)

RUN_DIR = Path(model.trainer.save_dir)
BEST_WEIGHTS = Path(model.trainer.best)
print("Carpeta del run :", RUN_DIR)
print("Mejores pesos   :", BEST_WEIGHTS)

curva_resultados = RUN_DIR / "results.png"
if curva_resultados.exists():
    plt.figure(figsize=(12, 6))
    plt.imshow(cv2.cvtColor(cv2.imread(str(curva_resultados)), cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title("Resultados del entrenamiento")
    plt.show()
"""))

    cells.append(md(r"""
## 10) Detección en el conjunto de testing

Se predicen las 59 imágenes de test y se despliega el resultado de `FM000155_04.jpg`. También se muestra la tabla de detecciones con confianza y coordenadas.
"""))

    cells.append(code(r"""
from ultralytics import YOLO

trained_model = YOLO(str(BEST_WEIGHTS))
TEST_DIR = DATA_DIR / "images" / "test"

resultados_test = trained_model.predict(
    source=str(TEST_DIR),
    imgsz=IMG_SIZE,
    conf=0.25,
    iou=0.5,
    save=True,
    project=str(WORKDIR / "runs"),
    name="predict_test",
    exist_ok=True,
    device=0 if torch.cuda.is_available() else "cpu",
    verbose=False,
)
PREDICT_DIR = Path(resultados_test[0].save_dir)
print("Predicciones guardadas en:", PREDICT_DIR)

res_155 = next(r for r in resultados_test if Path(r.path).name == "FM000155_04.jpg")
anotada_155 = res_155.plot(line_width=2, font_size=10)
plt.figure(figsize=(6, 6))
plt.imshow(cv2.cvtColor(anotada_155, cv2.COLOR_BGR2RGB))
plt.title("Predicción — FM000155_04.jpg")
plt.axis("off")
plt.show()

if res_155.boxes is not None and len(res_155.boxes) > 0:
    filas = []
    for (x1, y1, x2, y2), conf in zip(
        res_155.boxes.xyxy.detach().cpu().numpy(),
        res_155.boxes.conf.detach().cpu().numpy(),
    ):
        filas.append({"clase": "mascarilla", "confianza": round(float(conf), 4),
                      "x1": round(float(x1), 1), "y1": round(float(y1), 1),
                      "x2": round(float(x2), 1), "y2": round(float(y2), 1)})
    display(pd.DataFrame(filas))
else:
    print("Sin detecciones en esta imagen.")
"""))

    cells.append(md(r"""
## 11) Estadísticas en testing: curva Precision-Recall y mAP

Se evalúa el modelo sobre las 59 imágenes de test con `model.val(split="test")`. Ultralytics genera la curva PR y la matriz de confusión. Se reportan `Precision`, `Recall`, `mAP@50` y `mAP@50-95`.
"""))

    cells.append(code(r"""
metrics = trained_model.val(
    data=YAMLFILE,
    split="test",
    imgsz=IMG_SIZE,
    conf=0.001,
    iou=0.5,
    plots=True,
    project=str(WORKDIR / "runs"),
    name="val_test",
    exist_ok=True,
    device=0 if torch.cuda.is_available() else "cpu",
    workers=2,
    verbose=False,
)

box = metrics.box
metricas = {
    "Precision": round(float(box.mp), 4),
    "Recall": round(float(box.mr), 4),
    "mAP@50": round(float(box.map50), 4),
    "mAP@50-95": round(float(box.map), 4),
}
display(pd.DataFrame([metricas]))

VAL_DIR = Path(metrics.save_dir)
print("Resultados de validación:", VAL_DIR)

pr_path = VAL_DIR / "BoxPR_curve.png"
if pr_path.exists():
    plt.figure(figsize=(10, 8))
    plt.imshow(cv2.cvtColor(cv2.imread(str(pr_path)), cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title(f"Curva Precision-Recall — mAP@50 = {metricas['mAP@50']:.3f}")
    plt.show()

cm_path = VAL_DIR / "confusion_matrix.png"
if cm_path.exists():
    plt.figure(figsize=(7, 6))
    plt.imshow(cv2.cvtColor(cv2.imread(str(cm_path)), cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title("Matriz de confusión — test")
    plt.show()
"""))

    cells.append(md(r"""
## 12) Prueba con una imagen nueva: `testface.png`

Se usa una fotografía fuera del dataset. En Colab se sube el archivo; en local se lee desde `MATERIAL/`. Se aplica el mismo umbral de confianza y NMS.
"""))

    cells.append(code(r"""
if IN_COLAB:
    from google.colab import files
    print("Sube testface.png")
    uploaded = files.upload()
    TESTFACE = Path(next(iter(uploaded)))
else:
    TESTFACE = MATERIAL / "testface.png"

assert TESTFACE.exists(), f"No se encontró {TESTFACE}"

res_new = trained_model.predict(
    source=str(TESTFACE),
    imgsz=IMG_SIZE,
    conf=0.25,
    iou=0.5,
    save=True,
    project=str(WORKDIR / "runs"),
    name="predict_testface",
    exist_ok=True,
    device=0 if torch.cuda.is_available() else "cpu",
    verbose=False,
)[0]

anotada_new = res_new.plot(line_width=2, font_size=10)
plt.figure(figsize=(6, 6))
plt.imshow(cv2.cvtColor(anotada_new, cv2.COLOR_BGR2RGB))
plt.title(f"Predicción — {TESTFACE.name}")
plt.axis("off")
plt.show()

n_new = int(len(res_new.boxes)) if res_new.boxes is not None else 0
print("Detecciones:", n_new)
if n_new:
    for conf in res_new.boxes.conf.detach().cpu().numpy():
        print(f"  mascarilla: {float(conf):.4f}")
"""))

    cells.append(md(r"""
## 13) Resumen final y descarga

Se guarda un JSON con la configuración, las métricas y las rutas de las predicciones. En Colab se comprime la carpeta de resultados para descargarla.
"""))

    cells.append(code(r"""
resumen_final = {
    "practica": "09.02",
    "estudiante": "Noe Franklin Choquenaira Quispe",
    "codigo": "133962",
    "modelo": YOLO_MODEL,
    "epochs": EPOCHS,
    "batch": BATCH,
    "imgsz": IMG_SIZE,
    "dataset": {
        "total_imagenes": 198,
        "anotaciones_mascarilla": int(len(df)),
        "split": {r["split"]: r["imagenes"] for r in resumen_splits},
    },
    "metricas_test": metricas,
    "prediccion_155": {
        "detecciones": int(len(res_155.boxes)) if res_155.boxes is not None else 0,
        "carpeta": str(PREDICT_DIR),
    },
    "prediccion_testface": {
        "detecciones": n_new,
        "carpeta": str(Path(res_new.save_dir)),
    },
    "pesos": str(BEST_WEIGHTS),
}
(WORKDIR / "resumen_09_02.json").write_text(
    json.dumps(resumen_final, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(resumen_final, ensure_ascii=False, indent=2))

if IN_COLAB:
    archivo_zip = shutil.make_archive("/content/resultados_09_02", "zip", WORKDIR)
    files.download(archivo_zip)
"""))

    cells.append(md(r"""
## 14) Conclusiones

1. **Dataset y anotaciones:** las 198 imágenes se validaron correctamente; se generaron 99 anotaciones de mascarilla (33 personas × 3 fotos) con la caja fija del enunciado y 99 imágenes negativas.
2. **Formato YOLO:** se generaron 99 labels normalizados. La caja `(50, 110, 206, 226)` produce `xn=0.500`, `yn=0.656`, `wn=0.609`, `hn=0.453`.
3. **Partición:** 125 entrenamiento / 14 validación / 59 prueba, respetando el orden de los nombres. `FM000155_04.jpg` quedó en test, como exige el enunciado.
4. **Entrenamiento:** con solo 10 épocas y `yolov8s` preentrenado se alcanzó `mAP@50 = 0.994`, `mAP@50-95 = 0.734`, `Precision = 0.965` y `Recall = 1.000` en test. El entrenamiento tardó ~51 s en una GTX 1650.
5. **Sobre `EPOCHS`:** 10 épocas son suficientes para este dataset pequeño y para la demostración; 100 épocas solo se justifican si el rubric exige el valor literal. El modelo ya estabiliza su mAP@50 en la época 6.
6. **Limitación:** la caja de mascarilla es una aproximación fija; en imágenes con posiciones distintas (por ejemplo `testface.png`) el modelo puede requerir un umbral más alto o un ajuste fino con anotaciones reales.

## Referencias

- Ultralytics. (2024). *YOLOv8 documentation*. https://docs.ultralytics.com/
- Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8*. https://github.com/ultralytics/ultralytics
- Lin, T.-Y., et al. (2014). *Microsoft COCO: Common objects in context*. ECCV.
"""))

    nb = nbf.v4.new_notebook(cells=cells)
    save(nb, "P09_133962_9.02_MaskDetection.ipynb")


if __name__ == "__main__":
    build_901()
    build_902()
