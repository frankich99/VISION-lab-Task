# Tarea 05 — Clasificación Bikes3

## Abrir la entrega

El informe actual tiene **14 páginas**, dentro del máximo de 15, **sin bibliografía**.
Integra las **13 figuras detalladas** en su sección correspondiente, sin recortes:
dataset, distribución, preprocesamiento, arquitectura, curvas, métricas,
las tres matrices grandes, nueve aciertos, nueve errores y confianza.

- **Informe PDF:** `../LATEX/main.pdf` (copia de `latex/main.pdf`).
- **Fuente LaTeX:** `../LATEX/main.tex`; informe visual completo con tablas y código esencial.
- **Cuaderno ejecutado:** `../COLAB/CNN_Bikes3_completo.ipynb`.
- **Para Overleaf:** `entrega_latex_overleaf.zip`; subirlo como proyecto ZIP.
- **Datos verificados:** Noe Franklin Choquenaira Quispe, código 133962;
  Visión por Computador, semestre 2026-II. Fuente: portada de `labo 07/latex/main.tex`.

Los originales están intactos en `../MATERIAL-DE-DESARROLLO/`. `labo 07` se usó
como referencia de estructura, portada, escudo y datos académicos;
no se modificó ni se reutilizaron sus resultados experimentales.
Todo el desarrollo se conserva en esta carpeta `proceso`. Las carpetas superiores
`LATEX`, `COLAB`, `PYTHON` e `IMG` contienen copias finales para facilitar la entrega.

## Qué se desarrolló

1. Auditoría de las **762 imágenes**: 450 train, 60 val y 252 test; 3 clases balanceadas.
2. Compatibilidad con los cuatro nombres ausentes en las utilidades de la plantilla.
3. CNN original: dos convoluciones, dos max-pooling y dos capas densas.
4. Entrenamiento real con semilla 42, Adam, selección por validación y parada temprana.
5. **13 figuras detalladas integradas** en el informe y en Colab. Los tres paneles
   resumidos anteriores permanecen disponibles en `img/` como material adicional.
6. Evaluación del mejor checkpoint en train/val/test, predicciones CSV y métricas JSON.
7. Informe al estilo de `labo 07`: objetivo, metodología, resultados y discusión
   directa, sin bibliografía. El código completo permanece en Python y Colab.
   Las versiones anteriores se conservan en `respaldo_informe_extenso/` (26 páginas)
   y `respaldo_informe_7_paginas/`.

### Resultados de la ejecución entregada

| Conjunto | Imágenes | Aciertos | Exactitud | Macro-F1 |
|---|---:|---:|---:|---:|
| Entrenamiento | 450 | 416 | 92,44 % | 0,9238 |
| Validación | 60 | 53 | 88,33 % | 0,8840 |
| Prueba | 252 | 218 | **86,51 %** | **0,8658** |

Mejor época: **13**; épocas completadas: **25**. El conjunto de prueba no se
usó para gradientes, selección de checkpoint ni parada temprana.

## Reproducir

Ejecutar desde la raíz de `TAREA 05`:

```powershell
python -m pip install -r proceso/requirements.txt
python proceso/python/verificar.py
```

Para regenerar figuras, PDF y cuaderno y volver a comprobar y publicar la entrega:

```powershell
python proceso/python/reproducir.py
```

Este comando reejecuta el entrenamiento del cuaderno en `salidas_cuaderno/`,
sin modificar los pesos canónicos de `modelos/`. La ejecución independiente del
cuaderno reproduce las tres matrices del script, lo que se verifica automáticamente.

Para **recalcular el experimento canónico** y después reconstruir todo:

```powershell
python proceso/python/reproducir.py --entrenar
```

Antes de hacerlo, respaldar `modelos/`, `resultados/` y cualquier cambio propio
en la entrega. El entrenamiento reemplaza sus artefactos generados, pero no el material original.
El publicador no sobrescribe copias finales modificadas por el usuario: se detiene para conservarlas.

### Pasos individuales

```powershell
python proceso/python/preparar_datos.py
python proceso/python/entrenar.py
python proceso/python/generar_figuras.py
python proceso/python/generar_figuras_resumen.py
python proceso/python/generar_informe.py
python proceso/python/generar_cuaderno.py
python proceso/python/ejecutar_cuaderno.py
python proceso/python/verificar.py
python proceso/python/publicar.py
```

`generar_cuaderno.py` reconstruye el cuaderno y borra **sus salidas generadas**;
`ejecutar_cuaderno.py` vuelve a incorporarlas. No ejecutar el generador solo antes de entregar
si se desea conservar un cuaderno con resultados visibles.

### LaTeX / Overleaf

No necesita `minted`, shell-escape ni BibTeX. Usar pdfLaTeX. Dentro de `LATEX/`:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

Para editar la versión de desarrollo, usar `proceso/latex/autor.tex` y recompilar
con `generar_informe.py`. La copia final `LATEX/autor.tex` también es editable de manera
independiente; el publicador respetará su modificación y no la reemplazará silenciosamente.

### Colab

1. Abrir `COLAB/CNN_Bikes3_completo.ipynb`.
2. Ejecutar todas las celdas en orden.
3. Cuando se solicite, subir **solo** `MATERIAL-DE-DESARROLLO/bikes3.zip`.
4. Las utilidades están incluidas; las dependencias faltantes se instalan desde el cuaderno.
5. Resultados nuevos: `salidas_cuaderno/`. Se fuerza CPU para mantener el protocolo del informe.
   El cuaderno usa una ruta relativa, portable entre Colab, Drive y Classroom; no usa
   rutas de tu laptop ni descarga archivos automáticamente.
6. El cuaderno audita las 762 imágenes, guarda predicciones CSV y genera las **13 figuras**
   en PNG y PDF con los mismos algoritmos usados en el informe; todas se muestran como salidas.
7. Al finalizar crea `salidas_cuaderno/resultados_bikes3_colab.zip` con imágenes,
   pesos, métricas y figuras. Para conservarlo, descarga ese único ZIP desde el panel de
   archivos de Colab; no se generan copias adicionales fuera de esa carpeta.

**Estructura corregida según la plantilla y las fotos de clase:**

| Apartado | Código y salida en el mismo lugar |
|---|---|
| 2. Librerías y carga | Importaciones, configuración y extracción del ZIP. |
| 3. Train/Val/Test | `ImageLoader`, conteos, auditoría, distribución, muestras y preprocesamiento. |
| 4. Modelo CNN | Clase `SimpleCNN`, parámetros y diagrama de arquitectura. |
| 5. Entrenamiento | `train_model`, optimizador, ejecución, tabla de épocas y checkpoints. |
| 6. Gráficas | `plot_results` seguido de las dos curvas solicitadas. |
| 7. Evaluación | `evaluate_model` y tres llamadas independientes: cada una seguida de accuracy, Classification Report y su matriz. También métricas por clase, aciertos, errores y confianza. |

Las 13 figuras aparecen **una sola vez, debajo del código que las produce**.
No hay un bloque final separado que vuelva a mostrarlas. La revisión automática
de esta organización está en `python/auditar_cuaderno.py` y su resultado en
`resultados/estructura_cuaderno.json`. El cuaderno anterior y sus salidas se
conservan en `respaldo_colab_antes_reestructura/`.

El código usa una API compatible con PyTorch >= 2.6. Las versiones exactas observadas están
en `requirements-entorno.txt`. La reproducibilidad bit a bit no está garantizada entre
distintas versiones, sistemas o dispositivos. Los rangos de `requirements.txt` son orientativos;
la pareja `torch`/`torchvision` debe instalarse en versiones compatibles.

### Inferencia en otra imagen

```powershell
python proceso/python/predecir.py "ruta\imagen.png"
```

La inferencia carga `best_model.pt`, repite el letterbox y devuelve clase y probabilidades.

## Evidencia y límites

- `resultados/auditoria_dataset.json`: tamaños, clases, SHA-256 y duplicados exactos.
- `resultados/inventario_imagenes.csv`: inventario de todas las imágenes y sus hashes.
- `resultados/experimento.json`: configuración, versiones, tiempos, selección y hash de pesos.
- `resultados/historial.csv`: pérdidas y exactitudes por época.
- `resultados/metricas.json` y `predicciones_*.csv`: evaluación y probabilidades por imagen.
- `resultados/validacion_por_epoca/`: matrices y 16 predicciones fijas por época.
- `resultados/verificacion.txt`: comprobaciones automáticas.
- `resultados/estructura_cuaderno.json`: posición de funciones, figuras y reportes por apartado.
- `revision_pdf/contacto_pdf.png`: vista de todas las páginas para revisión visual.

No se encontraron duplicados exactos de píxeles. **Eso no certifica independencia de sujetos
o escenas**. Se realizó una sola semilla, con validación pequeña y resolución reducida.
El softmax no garantiza certeza. Esta entrega es una clasificación académica, no un detector
de objetos ni un sistema de seguridad vial.
