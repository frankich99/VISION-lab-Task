# Guía Técnica de Reproducción y Auditoría — `TAREA 09`

Este directorio (`proceso/`) concentra el flujo reproducible completo de la **Tarea 09** (Práctica 10: Búsqueda Facial con `MTCNN + AdaFace` sobre `loreto.zip` y Anexo Técnico de Arquitecturas GAN de la `UNIDAD III`).

## 1. Pipeline reproducible paso a paso

Desde la raíz `F:\unsaac\vision\TAREAS\TAREA 09` usando el entorno virtual con PyTorch + CUDA (`C:\Users\madar\cv-ai\.venv\Scripts\python.exe`):

1. **`preparar_datos.py`:** extrae limpiamente `MATERIAL-DE-DESARROLLO/loreto.zip` hacia `proceso/datos/loreto/` excluyendo `__MACOSX` y `._*`, valida las `6` imágenes RGB (`loreto.jpg` + `fotos/ing01.jpg..ing05.jpg`) y guarda `proceso/resultados/auditoria_datasets.json`.
2. **`ejecutar_experimentos.py`:** ejecuta MTCNN + AdaFace `ir_101 / webface12m` en GPU, construye `X (1×512)`, `BB (32×5)`, `Y (32×512)` y `s = Y @ X.T` (`th = 0.45`), realiza la ablación de alineamiento Umeyama 5 puntos, audita las arquitecturas PyTorch de `DCGAN` y `f-AnoGAN` (`gan_arquitecturas.py`), corre el estrés de resolución `112 → 56 → 28 → 14 px` y guarda `metricas.json`, `detecciones_galeria.csv` y `modelos/searchface_artefactos.npz`.
3. **`generar_figuras.py`:** genera las `12` figuras académicas individuales (`240 DPI` `.png` + `.pdf` vectorial, estrictamente `1` panel por figura) en `proceso/img/` y sincroniza copias hacia `IMG/`, `proceso/latex/img/` y `LATEX/img/` (solo `.pdf` en `LATEX/img/`).
4. **`generar_informe.py`:** genera `datos_resultados.tex` y las tablas `tabla_*.tex` automáticamente desde `metricas.json`, compila `main.tex` en `2` pasadas de `pdflatex` y construye `proceso/entrega_latex_overleaf.zip`.
5. **`revisar_pdf.py`:** audita `main.pdf` y `main.log` con PyMuPDF (0 errores, 0 `??`, 0 bloques fuera de página, 0 `Overfull > 5 pt`) y exporta cada página como `proceso/pruebas/paginas_pdf/pagina_XX.png` para inspección visual.
6. **`generar_cuaderno.py` + `ejecutar_cuaderno.py` + `auditar_cuaderno.py`:** genera, ejecuta de principio a fin con `nbclient` y audita `Practica_10_SearchFace_NoeChoquenaira_133962.ipynb` (`10` secciones `0..9`, `12` salidas `image/png` individuales, `0` errores, `0` base64 en Markdown).
7. **`publicar.py`:** sincroniza todos los artefactos hacia `COLAB/`, `IMG/`, `LATEX/` y `PYTHON/`, reconstruye `entrega_latex_overleaf.zip` y registra hashes SHA-256 en `archivos_publicados.json` y `trazabilidad_final.json`.
8. **`verificar_entrega.py`:** valida los 5 controles integrales (integridad SHA-256 de `MATERIAL-DE-DESARROLLO/`, figuras, cuaderno ejecutado, compilación limpia del ZIP de Overleaf y coherencia numérica `metricas.json ↔ datos_resultados.tex`).

## 2. Reglas técnicas verificadas automáticamente

- **Integridad del material docente:** `loreto.zip` y `Practica_10_SearchFace.ipynb` intactos bit a bit en `MATERIAL-DE-DESARROLLO/`.
- **Política estricta de figura individual:** prohibidos `subfigure`, `subcaption`, `plt.subplots(1, 2)`, `GridSpec` e imágenes `base64` en Markdown. La tira comparativa de Sección 8 se ensambla como un único lienzo RGB renderizado en un solo eje.
- **Cero hardcoding en LaTeX:** todas las métricas experimentales de `main.tex` provienen de `datos_resultados.tex` y `tabla_*.tex`.
- **Portabilidad Colab GPU `T4` / Local:** el cuaderno detecta `IN_COLAB`, resuelve `net.py` y `loreto.zip` automáticamente y guarda sus salidas en `salidas_cuaderno/`.
