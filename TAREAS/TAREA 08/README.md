# Tarea 08 — Reconocimiento Facial (1:1 y 1:N) con AdaFace y Análisis Biométrico

## Datos académicos

- **Universidad:** Universidad Nacional de San Antonio Abad del Cusco (UNSAAC)
- **Escuela Profesional:** Ingeniería Informática y de Sistemas
- **Asignatura:** Visión por Computador (`2026-II`)
- **Docente:** Mg. Hans Harley Ccacyahuillca Bejar
- **Estudiante:** **Noe Franklin Choquenaira Quispe** — Código **`133962`**

## Entregables principales

- **Informe académico PDF:** [LATEX/main.pdf](LATEX/main.pdf)
- **Fuente editable LaTeX:** [LATEX/main.tex](LATEX/main.tex) (con macros automáticas en [LATEX/datos_resultados.tex](LATEX/datos_resultados.tex) y tablas en `LATEX/tabla_*.tex`)
- **Paquete autocontenido para Overleaf:** [proceso/entrega_latex_overleaf.zip](proceso/entrega_latex_overleaf.zip)
- **Cuaderno Google Colab completo y ejecutado:** [COLAB/FaceRecognition_AdaFace_completo.ipynb](COLAB/FaceRecognition_AdaFace_completo.ipynb)
- **Figuras individuales (`17` PNG + `17` PDF):** [IMG/](IMG/)
- **Scripts modulares y dependencias:** [PYTHON/](PYTHON/)
- **Guía técnica de reproducción y auditoría:** [proceso/README.md](proceso/README.md)

## Estructura de carpetas

| Carpeta | Contenido y propósito |
|---|---|
| `COLAB/` | Copia final ejecutada de `FaceRecognition_AdaFace_completo.ipynb`, portable a Google Colab (GPU T4 o CPU) con rutas relativas en `salidas_cuaderno/`. |
| `LATEX/` | Fuente editable del informe (`main.tex`, `autor.tex`, `datos_resultados.tex`, `tabla_*.tex`), PDF compilado (`main.pdf`) y subcarpeta `img/` (`escudo.png` + los `17` PDF vectoriales). |
| `IMG/` | Colección completa de las **17 figuras individuales** en formato dual de alta resolución (`.png` a 240 DPI y `.pdf` vectorial, `34` archivos). |
| `PYTHON/` | Copia limpia de los módulos de extracción, experimentación biométrica, generación gráfica, compilación de informe, publicación y auditoría, junto con `requirements.txt` y `requirements-entorno.txt`. |
| `MATERIAL-DE-DESARROLLO/` | Material original del docente conservado **intacto** (`13_AnalisisFacial.pptx.pdf`, `FaceRecognition_AdaFace.ipynb`, `ORL.zip`, `faces_ARLQ.zip`, `merylstreep1.png`, `merylstreep2.png`, `arturovidal.png`). |
| `proceso/` | Espacio de trabajo reproducible con configuración declarativa (`config.json`), datos extraídos sin metadatos espurios, embeddings `.npz`, métricas `.json`/`.csv`, pruebas limpias de compilación y el paquete `entrega_latex_overleaf.zip`. |

## Síntesis experimental (`MTCNN` + `AdaFace ir_101 / webface12m`)

1. **Caso básico de verificación 1:1 ($\theta = 0{,}45$):** exactitud del **100 %** (`3/3` pares). Similitud coseno genuina Meryl Streep 1 vs. Meryl Streep 2 de **`0,7891`** ($> 0{,}45$) frente a puntajes impostores contra Arturo Vidal de **`0,0570`** y **`0,1114`** ($\le 0{,}45$).
2. **Dataset `ORL` (`400` imágenes, `40` sujetos $\times$ `10` muestras, `80×80` px):** separación perfecta entre distribuciones genuina ($\mu_G = 0{,}7593$) e impostora ($\mu_I = 0{,}0246$), alcanzando **`EER = 0,00 %`**, **`AUC = 1,0000`**, $d' = 6{,}8609$ (`7,4808` sin diagonal) e identificación 1:N **Rank-1 = `100,00 %`** (`360/360`).
3. **Dataset `AR-LQ` (`3 600` imágenes, `100` sujetos $\times$ `36` condiciones):** en verificación 1:1 exhaustiva (`129 600` pares genuinos y `12 830 400` impostores) obtiene **`EER = 14,75 %`** (`15,08 %` fuera de la diagonal, $\theta_{\text{EER}} = 0{,}1202$, **`AUC = 0,8942`**, $d' = 2{,}0062$) e identificación 1:N global **Rank-1 = `89,97 %`** (`3 149 / 3 500`, Rank-5 = `92,31 %`). Sobre imágenes originales (`02-26`) alcanza **Rank-1 = `99,88 %`**, conservando **`100,00 %`** de `B1` a `B4` y en `L1` (`48×66`), degradándose únicamente bajo desenfoque extremo (`B5`: `58,00 %`) y submuestreo severo (`L3` `15×22`: `27,00 %`; `L4` `8×11` y `L5` `5×7`: `1,00 %`), donde la norma $\lVert\mathbf{z}\rVert_2$ de AdaFace refleja fielmente la pérdida de calidad visual (`25,28` $\to$ `11,28`).

Todas las visualizaciones del cuaderno y del informe cumplen estrictamente la política de **una única imagen o gráfico individual por figura** (`17` figuras independientes, sin mosaicos ni subfiguras).

## Ejecución rápida

- **En Google Colab:** subir y abrir `COLAB/FaceRecognition_AdaFace_completo.ipynb`, seleccionar entorno GPU (`T4`) y ejecutar todas las celdas en orden (`Entorno de ejecución -> Ejecutar todas`), cargando los archivos de `MATERIAL-DE-DESARROLLO/` cuando la celda de ingesta lo solicite si no están ya presentes en la sesión.
- **Reproducción y verificación local (desde la raíz `TAREA 08`):**

```powershell
python -m pip install -r proceso/requirements.txt
python proceso/python/preparar_datos.py
python proceso/python/ejecutar_experimentos.py
python proceso/python/generar_figuras.py
python proceso/python/generar_informe.py
python proceso/python/generar_cuaderno.py
python proceso/python/ejecutar_cuaderno.py
python proceso/python/auditar_cuaderno.py
python proceso/python/publicar.py
python proceso/python/verificar_entrega.py
```
