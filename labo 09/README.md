# Laboratorio 09 — Detección de objetos con YOLOv8

**UNSAAC — Visión por Computador — 2026-II**  
**Estudiante:** Noe Franklin Choquenaira Quispe — **133962**  
**Docente:** Mg. Hans Harley Ccacyahuillca Bejar

Entrega completa de las prácticas **09.01** (inferencia con pesos preentrenados, sin entrenamiento) y **09.02** (detección de mascarillas con ajuste fino).

---

## Estructura

```text
UND3/
├── COLAB/
│   ├── P09_133962_9.01_PesosPreentrenados.ipynb   # cuaderno ejecutado, imágenes + video
│   └── P09_133962_9.02_MaskDetection.ipynb        # cuaderno ejecutado, pipeline completo
├── LATEX/
│   ├── main.tex                                  # informe APA 7
│   ├── main.pdf                                  # informe compilado
│   ├── secciones/                                # introducción, marco, metodología, resultados...
│   └── img/                                      # figuras del informe
├── PYTHON/
│   ├── p09_01_pretrained_inference.py            # CLI de inferencia COCO (sin train)
│   ├── p09_02_mask_detection.py                  # pipeline: datos, train, val, predict
│   ├── make_report_figures.py                    # figuras del informe
│   ├── build_notebooks.py                        # genera los .ipynb
│   ├── run_notebooks.py                          # ejecuta y embebe salidas
│   ├── requirements.txt
│   ├── runs_lab09_01/                            # imágenes, video, CSV y JSON
│   └── runs_lab09_02/                            # dataset, pesos, curvas y métricas
└── MATERIAL/
    ├── YOLOimages_eye_mouth.zip
    ├── YOLObb_eye_mouth.csv
    ├── urbanview.jpg / street_test.jpg / testface.png
    ├── traffic_test.mp4 / tracking_example.mp4
    └── Practica09.01...ipynb / Practica09.02...ipynb / PDF de clase
```

---

## Resultados principales

| Práctica | Resultado |
|---|---|
| 09.01 — imágenes | 18 detecciones: 13 en `urbanview.jpg` y 5 en `street_test.jpg` |
| 09.01 — video | 490 detecciones en 647 frames, 25.78 fps |
| 09.02 — dataset | 198 imágenes, 99 anotaciones, split 125/14/59 |
| 09.02 — test | **mAP@50 = 0.9940**, mAP@50-95 = 0.7335, P = 0.9645, R = 1.0000 |

---

## Decisión sobre `EPOCHS`

El enunciado pide **100 épocas**. El docente autorizó **10 épocas** para evitar demoras. En esta entrega se usa:

```python
EPOCHS = 10           # recomendado y autorizado
EPOCHS_ENUNCIADO = 100  # valor literal del enunciado
```

Justificación: con 125 imágenes y una sola clase, el mAP@50 de validación se estabiliza en la época 8 (0.995) y el entrenamiento tarda ~51 s en una GTX 1650. Para cumplir el enunciado al pie de la letra, cambia `EPOCHS = EPOCHS_ENUNCIADO` en el cuaderno o ejecuta `--epochs 100`.

---

## Reproducción

```bash
pip install -r PYTHON/requirements.txt

# 09.01: solo pesos preentrenados, sin entrenamiento
python PYTHON/p09_01_pretrained_inference.py

# 09.02: pipeline completo con 10 épocas
python PYTHON/p09_02_mask_detection.py --epochs 10

# 09.02: versión literal del enunciado
python PYTHON/p09_02_mask_detection.py --epochs 100

# Figuras y compilación del informe
python PYTHON/make_report_figures.py
cd LATEX && pdflatex main.tex && pdflatex main.tex
```

En Google Colab: abre el cuaderno de `COLAB/`, activa GPU y sube los archivos que solicita cada celda (`YOLOimages_eye_mouth.zip`, `urbanview.jpg`, `street_test.jpg`, `traffic_test.mp4`, `testface.png`).

---

## Salidas verificables

- `PYTHON/runs_lab09_01/json/resumen.json`
- `PYTHON/runs_lab09_01/video/traffic_test_pred.mp4`
- `PYTHON/runs_lab09_02/anotaciones_mascarilla.csv`
- `PYTHON/runs_lab09_02/metricas_test.json`
- `PYTHON/runs_lab09_02/runs/mask_yolov8s/weights/best.pt`
- `PYTHON/runs_lab09_02/runs/val_test/BoxPR_curve.png`
- `LATEX/main.pdf`
