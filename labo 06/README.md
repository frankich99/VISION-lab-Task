# Universidad Nacional de San Antonio Abad del Cusco (UNSAAC)
## Facultad de Ingeniería Eléctrica, Electrónica, Informática y Mecánica
### Escuela Profesional de Ingeniería Informática y de Sistemas
#### Visión por Computador — Semestre Académico 2026-II

---

# Práctica 06: Segmentación de Pulmones usando UNet (Deep Learning)

* **Docente:** Mg. Hans Harley Ccacyahuillca Bejar
* **Estudiante:** **Noe Franklin Choquenaira Quispe**
* **Código Universitario:** **133962**
* **Dataset:** Shenzhen Chest X-Ray Dataset (Colección NLM / NIH)
* **Formato de Entrega:** Informe Técnico en PDF (LaTeX) + Código Fuente Modular + Cuaderno Jupyter/Colab Autónomo

---

## 1. Verificación de Requisitos de la Guía Oficial (`06_Pulmones.ipynb`)

### Exportación del cuaderno a PDF

Para exportar `06_Pulmones.ipynb` desde VS Code se requiere tener instalado
Pandoc y XeLaTeX. Después de instalar las dependencias, reinicia VS Code para
que Jupyter actualice el `PATH` y vuelve a usar **Exportar > PDF**.

También puede generarse el archivo desde PowerShell:

```powershell
jupyter nbconvert --to pdf --output 06_Pulmones_exportado.pdf 06_Pulmones.ipynb
```

| N.° | Requisito de la Guía Oficial | Estado | Evidencia e Implementación |
|:---:|:---|:---:|:---|
| **1** | **Importación de Librerías y Definición de `device`** | **CUMPLE** | Librerías centralizadas en Celda 1 (`torch`, `torchvision`, `cv2`, `skimage`, `numpy`, `matplotlib`). `device = cuda` (NVIDIA GeForce GTX 1650). |
| **2** | **Descarga e Importación de Base de Datos** | **CUMPLE** | Extracción automatizada de `Shenzhen.zip` y copia de 40 pares basales a `project/images` y `project/segmentation` (`X0001.png` a `X0040.png`). |
| **3** | **Data Augmentation mediante Volteo Vertical** | **CUMPLE** | Copia a `imgplus` y `segplus`. Inversión vertical con `cv2.flip(im, 0)` de 30 imágenes (`A0001..A0030`) y 30 máscaras (`B0001..B0030`). Total: 70 pares. |
| **4** | **Definición de UNet y Funciones Auxiliares** | **CUMPLE** | Implementación de `Unet` (primera implementación), `train_epoch`, `eval_epoch`, `num_trainable_parameters`, `show_history`, `load_images`, `regionview`, `num2fixstr`, `UnetDataset`. |
| **5** | **Definición de Parámetros y Modelo** | **CUMPLE** | Configuración para $64 \times 64$ píxeles, `batch_size=10`, $n=64$, modelo `Unet` instanciado con $31,030,593$ parámetros entrenables. Verificación con tensor sintético. |
| **6** | **Definición de Conjuntos (Train / Val / Test)** | **CUMPLE** | Train (`ax, ay`): 62 pares; Val (`vx, vy`): 4 pares (\texttt{X0033}..\texttt{X0036}); Test (`qx, qy`): 4 pares (\texttt{X0037}..\texttt{X0040}). |
| **7** | **Definición de Dataset y DataLoaders** | **CUMPLE** | Creación de `train_dataset`, `train_dataloader` (7 batches) y `val_dataset`, `val_dataloader` (1 batch). |
| **8** | **Entrenamiento de 50 Épocas y Curvas de Pérdida** | **CUMPLE** | 50 épocas completadas con optimizador Adam ($\alpha=10^{-4}$) y MSE Loss. Gráfica de evolución temporal de pérdidas generada y guardada. |
| **9** | **Evaluación de Precision y Recall en Testing** | **CUMPLE** | Matriz de confusión global calculada ($TP=3220, FP=488, FN=512, TN=12164$). $\text{Precision} = 86.84\%$, $\text{Recall} = 86.28\%$, $F_1 = 86.56\%$, $IoU = 76.30\%$. |
| **10** | **Segmentación de Imagen de Prueba `X0039.png`** | **CUMPLE** | Generación de mosaico de 4 paneles: Imagen original, Segmentación ideal (GT), Máscara predicha UNet y superposición en falso color con `regionview`. |
| **11** | **Entrenamiento SIN Data Augmentation y Comparativa** | **CUMPLE** | Entrenamiento con base original (32 train, 4 val, 4 test). Cálculo de métricas ($\text{Precision}=86.03\%, \text{Recall}=85.16\%, F_1=85.59\%, IoU=74.81\%$). Visualización de `X0039.png` y tabla comparativa. |

---

## 2. Estructura Organizada del Directorio

```text
labo 06/
├── 06_Pulmones.ipynb                               # Cuaderno Jupyter/Colab PRINCIPAL con todas las salidas e imágenes
├── README.md                                       # Documentación técnica consolidada
├── requirements.txt                                # Especificación formal de dependencias de Python
├── .gitignore                                      # Filtro de exclusión para temporales y artefactos de compilación
├── Shenzhen.zip                                    # Archivo comprimido con la base de datos clínica original
├── Shenzhen/                                       # Directorio con imágenes médicas y máscaras anotadas (566 pares)
│   ├── img/                                        # Radiografías de tórax en escala de grises
│   └── mask/                                       # Segmentaciones manuales de referencia (Ground Truth)
│
├── project/                                        # Estructura de datos generada por el pipeline
│   ├── images/                                     # 40 imágenes originales normalizadas (X0001.png ... X0040.png)
│   ├── segmentation/                               # 40 máscaras ideales (X0001.png ... X0040.png)
│   ├── imgplus/                                    # 70 imágenes aumentadas (30 A0001...A0030 + 40 X0001...X0040)
│   └── segplus/                                    # 70 máscaras aumentadas (30 B0001...B0030 + 40 X0001...X0040)
│
├── models/                                         # Checkpoints de pesos neuronales entrenados
│   ├── unet_con_da.pth                             # Pesos del modelo entrenado CON Data Augmentation (124 MB)
│   └── unet_sin_da.pth                             # Pesos del modelo entrenado SIN Data Augmentation (124 MB)
│
├── colab/                                          # Entorno para ejecución en Google Colab
│   └── 06_Pulmones.ipynb                           # Réplica autónoma con visualización directa de gráficos base64
│
├── python/                                         # Código fuente modular en Python
│   ├── practica06_segmentacion_pulmones.py         # Script ejecutable end-to-end de entrenamiento y evaluación
│   └── generar_figuras_informe.py                  # Generador de figuras de alta definición para el informe
│
└── latex/                                          # Documento fuente y compilación del informe académico
    ├── main.tex                                    # Código fuente LaTeX formal (formato institucional UNSAAC)
    ├── main.pdf                                    # INFORME TÉCNICO OFICIAL CONSOLIDADO (10 páginas, 10.5 MB)
    └── img/                                        # Panel de figuras vectoriales y mapas de segmentación (300 DPI)
        ├── escudo.png                              # Emblema oficial de la UNSAAC
        ├── fig01_muestras_dataset.png              # Muestras del dataset clínico de Shenzhen
        ├── fig02_data_augmentation.png             # Demostración del volteo vertical especular (A0001 y B0001)
        ├── fig03_arquitectura_unet.png             # Esquema arquitectónico de la red U-Net (31.03M parámetros)
        ├── fig04_curvas_perdida_con_da.png         # Curva de pérdida Train vs Val (Con Data Augmentation)
        ├── fig05_curvas_perdida_sin_da.png         # Curva de pérdida Train vs Val (Sin Data Augmentation)
        ├── fig06_comparacion_convergencia.png      # Dinámica comparada de convergencia entre ambos modelos
        ├── fig07_segmentacion_x0039_con_da.png     # Panel 4x1 de segmentación en X0039.png (Con Data Augmentation)
        ├── fig08_segmentacion_x0039_sin_da.png     # Panel 4x1 de segmentación en X0039.png (Sin Data Augmentation)
        ├── fig09_comparativa_visual_x0039.png      # Mapeo de errores residuales y discrepancias anatómicas
        └── fig10_metricas_comparativas.png         # Diagrama de barras cuantitativo de métricas en Testeo
```

---

## 3. Cuadro Comparativo Oficial de Resultados (Testing)

Evaluación efectuada sobre las 4 radiografías independientes del conjunto de prueba (\texttt{X0037.png}, \texttt{X0038.png}, \texttt{X0039.png}, \texttt{X0040.png}):

| Indicador de Rendimiento | Con Data Augmentation (70 img) | Sin Data Augmentation (40 img) | Diferencia Absoluta | Interpretación Clínica / Técnica |
|:---|:---:|:---:|:---:|:---|
| **Verdaderos Positivos (TP)** | **3,220 px** | 3,178 px | $+42$ px | Mayor detección de tejido pulmonar periférico |
| **Falsos Positivos (FP)** | **488 px** | 516 px | $-28$ px | Menor sobre-segmentación en recesos mediastínicos |
| **Falsos Negativos (FN)** | **512 px** | 554 px | $-42$ px | Reducción de zonas anatómicas omitidas |
| **Verdaderos Negativos (TN)** | **12,164 px** | 12,136 px | $+28$ px | Delimitación superior del fondo y parrilla costal |
| **Precision** | **86.84\%** | 86.03\% | **+0.81\%** | Mayor confiabilidad y pureza de píxeles detectados |
| **Recall (Sensibilidad)** | **86.28\%** | 85.16\% | **+1.12\%** | Superior capacidad de captura del parénquima |
| **F1-Score (Dice)** | **86.56\%** | 85.59\% | **+0.97\%** | Mejor equilibrio armónico de contornos |
| **IoU (Jaccard Index)** | **76.30\%** | 74.81\% | **+1.49\%** | Incremento directo en solapamiento espacial |
| **MSE Pérdida Train (época 50)** | **0.0304** | 0.0488 | **-0.0184** | Convergencia optimizada en espacio de pesos |
| **MSE Pérdida Val (época 50)** | **0.0398** | 0.0534 | **-0.0136** | Mayor generalización y menor brecha de generalización |

---

## 4. Instrucciones de Reproducción y Ejecución

### A. Ejecución del Script Autónomo en Python
```bash
# Ejecutar pipeline completo de entrenamiento, inferencia y cálculo de métricas
python python/practica06_segmentacion_pulmones.py

# Regenerar todas las 10 figuras en alta resolución (300 DPI) para el informe
python python/generar_figuras_informe.py
```

### B. Compilación del Informe Técnico en LaTeX
```bash
cd latex
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
El archivo de salida `latex/main.pdf` contiene el informe formal completo de 10 páginas con carátula institucional, diagramas arquitectónicos, ecuaciones formales y discusión técnica.

---

## 5. Conclusiones Principales

1. **Eficacia de U-Net:** Las conexiones residuales de salto (*skip connections*) permitieron reconstruir límites anatómicos de alta fidelidad espacial a pesar de operar con imágenes submuestreadas a $64 \times 64$ píxeles, logrando un **IoU de 76.30\%** y un **F1 de 86.56\%**.
2. **Impacto Positivo de Data Augmentation:** La inyección de 30 imágenes invertidas verticalmente actuó como un regularizador implícito eficaz, aumentando el IoU en $+1.49\%$, elevando la sensibilidad en $+1.12\%$ y suprimiendo falsos positivos diafragmáticos.
3. **Eficiencia Computacional:** Mediante aceleración CUDA en GPU dedicada, el entrenamiento de 50 épocas requirió menos de 25 segundos, confirmando su aplicabilidad para prototipado rápido en telemedicina.
