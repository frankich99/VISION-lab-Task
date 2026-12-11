# Material de entrada — Laboratorio 09

Esta carpeta conserva los archivos originales de las prácticas. No se modificaron; los productos generados están en `COLAB/`, `PYTHON/` y `LATEX/`.

| Archivo | Descripción |
|---|---|
| `YOLOimages_eye_mouth.zip` | 198 imágenes JPG de 256×256 (33 personas × 6 fotos) para las prácticas 09.01 y 09.02. |
| `YOLObb_eye_mouth.csv` | Anotaciones originales de ojos y boca (495 cajas) usadas en el cuaderno base 09.01. |
| `urbanview.jpg` | Imagen urbana de 880×587 para inferencia con pesos COCO. |
| `street_test.jpg` | Imagen urbana de 810×1080 con bus y personas. |
| `child_face.jpg` | Imagen de rostro usada en el cuaderno base para probar el detector de ojos/boca. |
| `testface.png` | Imagen nueva de una persona con mascarilla para la prueba final de 09.02. |
| `traffic_test.mp4` | Video de tráfico de 768×432, 12 fps y 647 frames. |
| `tracking_example.mp4` | Video adicional de ejemplo para seguimiento. |
| `Practica09.01_YOLOv8_EyeMouth.ipynb` | Cuaderno original de la práctica 09.01 (detector de ojos/boca). |
| `Practica09.02_EjercicioPropuesto_MaskDetection.ipynb` | Enunciado original de la práctica 09.02. |
| `12-Detección de Obejetos.pptx.pdf` | Material de clase sobre detección de objetos. |

## Uso

- Para 09.01 se usan `urbanview.jpg`, `street_test.jpg` y `traffic_test.mp4` con `yolov8s.pt` preentrenado en COCO. No se entrena.
- Para 09.02 se usa `YOLOimages_eye_mouth.zip` para construir el detector de mascarillas y `testface.png` para la prueba externa.
