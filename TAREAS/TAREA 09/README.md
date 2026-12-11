# Tarea 09 — Práctica 10: Búsqueda Facial con MTCNN + AdaFace y Anexo Técnico de Arquitecturas GAN

## Datos académicos

- **Universidad:** Universidad Nacional de San Antonio Abad del Cusco (UNSAAC)
- **Facultad:** Ingeniería Eléctrica, Electrónica, Informática y Mecánica
- **Escuela Profesional:** Ingeniería Informática y de Sistemas
- **Asignatura:** Visión por Computador (`2026-II`)
- **Docente:** Mg. Hans Harley Ccacyahuillca Bejar
- **Estudiante:** **Noe Franklin Choquenaira Quispe** — Código **`133962`**

## Entregables principales

- **Informe académico PDF:** [LATEX/main.pdf](LATEX/main.pdf)
- **Fuente editable LaTeX:** [LATEX/main.tex](LATEX/main.tex) (con macros automáticas en [LATEX/datos_resultados.tex](LATEX/datos_resultados.tex) y tablas `LATEX/tabla_*.tex`)
- **Paquete autocontenido para Overleaf:** [proceso/entrega_latex_overleaf.zip](proceso/entrega_latex_overleaf.zip)
- **Cuaderno Google Colab completo, renombrado y ejecutado:** [COLAB/Practica_10_SearchFace_NoeChoquenaira_133962.ipynb](COLAB/Practica_10_SearchFace_NoeChoquenaira_133962.ipynb)
- **Figuras individuales (`12` PNG + `12` PDF):** [IMG/](IMG/)
- **Scripts modulares y dependencias:** [PYTHON/](PYTHON/)
- **Guía técnica de reproducción y auditoría:** [proceso/README.md](proceso/README.md)

## Estructura de carpetas

| Carpeta | Contenido y propósito |
|---|---|
| `COLAB/` | Copia final ejecutada de `Practica_10_SearchFace_NoeChoquenaira_133962.ipynb` (nombre cambiado según `WARNING-2`), portable a Google Colab GPU `T4` / CPU con salidas en `salidas_cuaderno/`. |
| `LATEX/` | Fuente editable del informe (`main.tex`, `autor.tex`, `datos_resultados.tex`, `tabla_*.tex`), PDF compilado (`main.pdf`) y subcarpeta `img/` (`escudo.png` + los `12` PDF vectoriales). |
| `IMG/` | Colección completa de las **12 figuras individuales** en formato dual de alta resolución (`.png` a 240 DPI y `.pdf` vectorial, `24` archivos). |
| `PYTHON/` | Copia limpia de todos los módulos reproducibles (`preparar_datos.py`, `adaface_utils.py`, `gan_arquitecturas.py`, `net.py`, `ejecutar_experimentos.py`, `generar_figuras.py`, `generar_informe.py`, `revisar_pdf.py`, `generar_cuaderno.py`, `ejecutar_cuaderno.py`, `auditar_cuaderno.py`, `publicar.py`, `verificar_entrega.py`) junto con `requirements.txt` y `requirements-entorno.txt`. |
| `MATERIAL-DE-DESARROLLO/` | Material original del docente conservado **intacto** y verificado por SHA-256 (`Practica_10_SearchFace.ipynb` y `loreto.zip`). |
| `proceso/` | Espacio de trabajo reproducible con configuración declarativa (`config.json`), datos limpios (`datos/loreto/`), artefactos `.npz`, métricas `.json`/`.csv`, revisión visual página por página del PDF y paquete `entrega_latex_overleaf.zip`. |

## Síntesis experimental (`MTCNN` + `AdaFace IR-101 / WebFace12M` + Anexo GAN)

1. **Enrolamiento (`loreto.jpg`, `256×256` px):** MTCNN localiza el rostro objetivo con confianza **`0,9990`** en `[62, 48, 200, 235]` (`138×187` px), generando el descriptor unitario $\mathbf{X}\in\mathbb{R}^{1\times 512}$ ($\|\mathbf{X}\|_2=1{,}0000$, norma de calidad $\|\mathbf{f}\|_2 = 24{,}48$).
2. **Detección multifacial (`BB`) y extracción (`Y`):** Sobre las `5` fotografías de la galería (`ing01.jpg` a `ing05.jpg`), MTCNN (`min_prob = 0,90`, `min_box_size = 24`) construye **`BB` de `32 × 5`** (`1 + 7 + 5 + 4 + 15 = 32` rostros, incluyendo un rostro impreso en el pendón de `ing02.jpg`) y la matriz **`Y` de `32 × 512`**.
3. **Matching matricial ($\mathbf{s} = \mathbf{Y}\mathbf{X}^{\mathsf{T}} > 0{,}45$):** Se identifican exactamente las **5 apariciones reales de Loreto** (`j = [0, 7, 10, 15, 18]`, una en cada imagen `k = 1..5`) con **Precisión = `100,00 %`**, **Recall = `100,00 %`**, **F1 = `100,00 %`** y **ROC-AUC = `1,0000`**:
   - **Flujo directo desde `BB`:** puntajes genuinos en `[0,5036; 0,6713]` ($\mu_G = 0{,}5926$), máximo distractor en **`0,1696`** (margen limpio de **`+0,3340`**, $d' = 9{,}14$).
   - **Ablación con alineamiento Umeyama (5 landmarks):** puntajes genuinos en `[0,7024; 0,7539]` ($\mu_G = 0{,}7295$, ganancia `+0,1370`), máximo distractor **`0,1281`** (margen limpio **`+0,5742`**, $d' = 16{,}39$).
4. **Anexo Técnico — Arquitecturas GAN (`UNIDAD III\GAN`) y verificación en baja resolución:**
   - **DCGAN (`DCGAN_Shuriken.ipynb`):** verificada en PyTorch sobre GPU (`G`: `3 576 704` páram., `D`: `2 765 568` páram., total `6 342 272`), documentando y corrigiendo el desbordamiento `uint8` módulo 256 de `shuriken_64x64.npy`.
   - **f-AnoGAN (`AnomalyDetection_f_AnoGan.ipynb`):** verificada en PyTorch (`G`: `8 540 483`, `D`: `9 454 081`, `E`: `10 494 592`, total `28 489 156` páram., WGAN-GP con `LayerNorm`, extractor `f(x)` de `8 192` dim. y pérdida `izif`).
   - **Estrés de resolución estilo SRGAN / Prieto et al. (PSIVT 2022):** sobre los `5` hallazgos de Loreto, la retención sobre $\theta = 0{,}45$ pasa de **`5/5` (`100 %`)** en `112×112` (`0,5926`) y `56×56` (`0,5862`), a **`4/5` (`80 %`)** en `28×28` (`0,5270`), y colapsa a **`0/5` (`0 %`)** en `14×14` (`0,2998`), confirmando cuantitativamente los límites discutidos en `14_GAN.pptx.pdf`.

Todas las visualizaciones del cuaderno y del informe cumplen estrictamente la política de **una única imagen o gráfico individual por figura** (`12` figuras independientes, sin subfiguras ni mosaicos multipanel).

## Ejecución rápida

- **En Google Colab:** subir y abrir `COLAB/Practica_10_SearchFace_NoeChoquenaira_133962.ipynb`, seleccionar entorno GPU (`T4`) y ejecutar todas las celdas en orden (`Entorno de ejecución -> Ejecutar todas`).
- **Reproducción y verificación local (desde la raíz `TAREA 09`):**

```powershell
python proceso/python/preparar_datos.py
python proceso/python/ejecutar_experimentos.py
python proceso/python/generar_figuras.py
python proceso/python/generar_informe.py
python proceso/python/revisar_pdf.py
python proceso/python/generar_cuaderno.py
python proceso/python/ejecutar_cuaderno.py
python proceso/python/auditar_cuaderno.py
python proceso/python/publicar.py
python proceso/python/verificar_entrega.py
```
