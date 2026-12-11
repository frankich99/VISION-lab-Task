# Tarea 08 — Guía Técnica de Desarrollo, Reproducción y Auditoría (`proceso/`)

## Datos verificados de la entrega

- **Estudiante:** Noe Franklin Choquenaira Quispe (código `133962`)
- **Asignatura:** Visión por Computador — Semestre `2026-II` (UNSAAC)
- **Docente:** Mg. Hans Harley Ccacyahuillca Bejar
- **Informe compilado:** `../LATEX/main.pdf` (sincronizado desde `latex/main.pdf`)
- **Fuente LaTeX:** `../LATEX/main.tex` + `datos_resultados.tex` + `tabla_*.tex`
- **Paquete Overleaf:** `entrega_latex_overleaf.zip` (listo para importar como proyecto ZIP en Overleaf con pdfLaTeX)
- **Cuaderno ejecutado:** `../COLAB/FaceRecognition_AdaFace_completo.ipynb`

El directorio `../MATERIAL-DE-DESARROLLO/` conserva intactos los **7 archivos originales** entregados por el docente, verificados criptográficamente mediante SHA-256. Todo el procesamiento, extracción limpia (excluyendo `__MACOSX`, `._*` y `.DS_Store`), inferencia con GPU/CPU, generación de figuras individuales, compilación documental y pruebas de humo reside dentro de `proceso/`, mientras que `../COLAB/`, `../LATEX/`, `../IMG/` y `../PYTHON/` almacenan las copias finales publicadas.

---

## Arquitectura del flujo en `proceso/`

| Ruta en `proceso/` | Descripción |
|---|---|
| `config.json` | Configuración declarativa del proyecto: modelo `AdaFace ir_101 / webface12m`, detector `MTCNN`, umbral base `0.45`, metadatos de `ORL` y `faces_ARLQ`, hashes SHA-256 del material original y lista canónica de las 17 figuras individuales (`single_image_per_figure: true`). |
| `requirements.txt` | Dependencias directas limpias para instalar el entorno de ejecución. |
| `requirements-entorno.txt` | Congelado exacto (`pip freeze`) del entorno virtual verificado con PyTorch + CUDA. |
| `datos/` | Imágenes extraídas de forma determinista: `basico/` (3 PNG), `ORL/` (400 PNG, `80×80`) y `faces_ARLQ/` (3 600 PNG + `readme.txt`). |
| `modelos/` | Recortes faciales y descriptores L2-normalizados (`512-D`) precalculados (`caso_basico_crops.npz`, `embeddings_orl.npz`, `embeddings_arlq.npz`). |
| `img/` | Las **17 figuras individuales** (`01_input_a1_meryl1` .. `17_arlq_degradacion_condiciones`) en formato `.png` (240 DPI) y `.pdf` vectorial (`34` archivos). |
| `latex/` | Fuentes LaTeX del informe (`main.tex`, `autor.tex`, `datos_resultados.tex`, `tabla_*.tex`), subcarpeta `img/` y documento compilado `main.pdf`. |
| `colab/` | Cuaderno `FaceRecognition_AdaFace_completo.ipynb` ejecutado y artefactos aislados en `colab/salidas_cuaderno/`. |
| `resultados/` | Evidencia cuantitativa y auditorías JSON/CSV (`auditoria_datasets.json`, `metricas.json`, `condiciones_arlq.csv`, `comparaciones_individuales.csv`, `estructura_cuaderno.json`, `archivos_publicados.json`, `trazabilidad_final.json`, `verificacion_entrega.json`). |
| `pruebas/overleaf_test/` | Entorno aislado donde `verificar_entrega.py` descomprime y compila desde cero `entrega_latex_overleaf.zip` con `pdflatex`. |

---

## Regla estricta de figuras individuales (`17` figuras)

Tanto en los scripts Python como en el cuaderno de Google Colab y en el informe LaTeX, cada archivo y cada entorno `\begin{figure}...\end{figure}` contiene **estrictamente una sola imagen o un solo gráfico** (`plt.subplots(figsize=...)` de un único panel, sin `subfigure`, `subcaption`, mosaicos ni imágenes base64 incrustadas en Markdown):

1. `01_input_a1_meryl1` — Imagen de entrada A1 (Meryl Streep 1).
2. `02_crop_a1_meryl1` — Rostro detectado y recortado por MTCNN en A1.
3. `03_input_a2_meryl2` — Imagen de entrada A2 (Meryl Streep 2).
4. `04_crop_a2_meryl2` — Rostro detectado y recortado por MTCNN en A2.
5. `05_input_b1_arturo` — Imagen de entrada B1 (Arturo Vidal).
6. `06_crop_b1_arturo` — Rostro detectado y recortado por MTCNN en B1.
7. `07_orl_matriz_similitud` — Mapa de calor de la matriz de similitud $\mathbf{Z} \in \mathbb{R}^{400 \times 400}$ en `ORL`.
8. `08_orl_curva_roc` — Curva ROC de verificación 1:1 en `ORL`.
9. `09_orl_distribuciones` — Distribuciones de puntajes genuinos e impostores en `ORL`.
10. `10_orl_fmr_fnmr` — Curvas FMR y FNMR en función del umbral $\theta$ en `ORL`.
11. `11_orl_curva_det` — Curva DET en escala de desviación normal en `ORL`.
12. `12_arlq_matriz_similitud` — Mapa de calor de la matriz de similitud $\mathbf{Z} \in \mathbb{R}^{3600 \times 3600}$ en `AR-LQ`.
13. `13_arlq_curva_roc` — Curva ROC de verificación 1:1 en `AR-LQ`.
14. `14_arlq_distribuciones` — Distribuciones de puntajes genuinos e impostores en `AR-LQ`.
15. `15_arlq_fmr_fnmr` — Curvas FMR y FNMR con umbral de operación $\theta_{\text{EER}}$ en `AR-LQ`.
16. `16_arlq_curva_det` — Curva DET en `AR-LQ`.
17. `17_arlq_degradacion_condiciones` — Evolución de Rank-1 (1:N) y norma de calidad $\lVert\mathbf{z}\rVert_2$ por condición en `AR-LQ` (`Orig.`, `B1..B5`, `L1..L5`).

---

## Resultados experimentales principales

| Dataset / Protocolo | Sujetos / Imágenes | Pares Genuinos | Pares Impostores | EER (%) | AUC | $d'$ | Rank-1 (1:N) | TAR @ $\theta=0{,}45$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Caso básico** | 2 / 3 | 1 | 2 | — | — | — | — | 100,00 % (`s1 = 0,7891`) |
| **ORL** (con diag.) | 40 / 400 | 4 000 | 156 000 | **0,00 %** | **1,0000** | 6,8609 | **100,00 %** (`360/360`) | 97,50 % |
| **ORL** (sin diag.) | 40 / 400 | 3 600 | 156 000 | **0,00 %** | **1,0000** | 7,4808 | **100,00 %** (`360/360`) | 97,50 % |
| **AR-LQ** (con diag.) | 100 / 3 600 | 129 600 | 12 830 400 | **14,75 %** | **0,8942** | 2,0062 | **89,97 %** (`3149/3500`) | 79,91 % |
| **AR-LQ** (sin diag.) | 100 / 3 600 | 126 000 | 12 830 400 | **15,08 %** | **0,8912** | 2,0143 | **89,97 %** (`3149/3500`) | 79,91 % |

---

## Reproducción local paso a paso

Ejecutar desde la raíz `F:\unsaac\vision\TAREAS\TAREA 08`:

```powershell
# 1. Instalar dependencias en un entorno virtual Python 3.10–3.12
python -m pip install -r proceso/requirements.txt

# 2. Extraer y auditar datasets desde MATERIAL-DE-DESARROLLO/ hacia proceso/datos/
python proceso/python/preparar_datos.py

# 3. Extraer embeddings con MTCNN + AdaFace (ir_101 / webface12m) y calcular métricas PyEER
python proceso/python/ejecutar_experimentos.py

# 4. Generar las 17 figuras individuales en PNG (240 DPI) y PDF vectorial
python proceso/python/generar_figuras.py

# 5. Generar tablas/macros LaTeX desde metricas.json y compilar proceso/latex/main.pdf
python proceso/python/generar_informe.py
python proceso/python/revisar_pdf.py

# 6. Construir, ejecutar y auditar el cuaderno de Google Colab
python proceso/python/generar_cuaderno.py
python proceso/python/ejecutar_cuaderno.py
python proceso/python/auditar_cuaderno.py

# 7. Publicar entregables en COLAB/, IMG/, LATEX/, PYTHON/ y crear entrega_latex_overleaf.zip
python proceso/python/publicar.py

# 8. Ejecutar auditoría integral de entrega (escribe proceso/resultados/verificacion_entrega.json)
python proceso/python/verificar_entrega.py
```

---

## Ejecución en Google Colab y compilación en Overleaf

### Google Colab
1. Abrir `COLAB/FaceRecognition_AdaFace_completo.ipynb` en Google Colab.
2. Activar aceleración por hardware GPU (`Entorno de ejecución -> Cambiar tipo de entorno de ejecución -> T4 GPU`; el cuaderno también soporta fallback automático a CPU).
3. Ejecutar todas las celdas en orden. El cuaderno instala `facenet-pytorch==2.6.0 --no-deps` y `pyeer`, descarga automáticamente `net.py` y el checkpoint oficial `adaface_ir101_webface12m.ckpt` desde Hugging Face (`VishalMishraTss/AdaFace`), y busca u ofrece subir `merylstreep1.png`, `merylstreep2.png`, `arturovidal.png`, `ORL.zip` y `faces_ARLQ.zip`.
4. Todos los artefactos generados durante la sesión de Colab (figuras individuales PNG/PDF, tablas CSV, métricas JSON y archivo comprimido descargable) se almacenan de forma limpia en la carpeta relativa `salidas_cuaderno/`.

### LaTeX / Overleaf
- **En Overleaf:** subir directamente `proceso/entrega_latex_overleaf.zip` mediante `New Project -> Upload Project` y compilar con **pdfLaTeX** (no requiere `minted`, `--shell-escape` ni BibTeX externo).
- **Localmente dentro de `LATEX/`:**

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```
