# Universidad Nacional de San Antonio Abad del Cusco (UNSAAC)
## Escuela Profesional de Ingeniería Informática y de Sistemas
### Visión por Computador — Semestre 2026-II

---

# Práctica 05: Binarización y Segmentación de Imágenes Digitales

* **Docente:** Mg. Hans Harley Ccacyahuillca Bejar
* **Estudiante:** **Noe Franklin Choquenaira Quispe**
* **Código Universitario:** **133962**
* **Formato de Entrega:** Informe Técnico en PDF + Código Fuente + Cuaderno Colab Único

---

## 1. Verificación de Requisitos de la Guía (`Practica05.pdf`)

| Requisito de la Guía Oficial | Estado | Evidencia / Implementación |
|:---|:---:|:---|
| **Binarización Global (Método de Otsu)** | **CUMPLE** | Umbral global óptimo calculado: $T^* = 150$. |
| **Binarización Adaptativa Gaussiana (2 ventanas)** | **CUMPLE** | Implementado con ventanas $11 \times 11$ y $31 \times 31$ ($C=8$). |
| **Cálculo e impresión del umbral $T$ de Otsu** | **CUMPLE** | Impreso en consola, visualizado en histograma y reportado. |
| **Panel gráfico $2 \times 2$ de binarización** | **CUMPLE** | Generado en alta definición (`latex/img/fig05_mosaico_binarizacion_2x2.png`). |
| **Preguntas de análisis de binarización** | **CUMPLE** | Respuestas detalladas sobre gradiente y compromiso ventana/ruido. |
| **Selección de 3 algoritmos de segmentación** | **CUMPLE** | 1. Felzenszwalb, 2. SLIC (Superpíxeles), 3. Watershed Morfológico. |
| **Misma imagen y preprocesamiento en los 3 métodos** | **CUMPLE** | `0a85e62973f2bcf6.jpg` con filtro Gaussiano $5 \times 5$ ($\sigma=1.0$). |
| **Registro de parámetros, semillas y marcadores** | **CUMPLE** | Máscaras de distancia y semillas visualizadas en gran formato. |
| **Completar Cuadro 1 comparativo** | **CUMPLE** | Tabla completa con parámetros, N.° de regiones, tiempos ($ms$) y calidad. |
| **Preguntas de análisis de segmentación** | **CUMPLE** | Análisis de fronteras, impacto de parámetros y sensibilidad al ruido. |
| **Estructura limpia sin duplicados** | **CUMPLE** | Carpetas `colab/` (un solo `.ipynb`), `latex/` y `python/`. |

---

## 2. Estructura Organizada del Directorio

```text
labo 05/
├── Practica05.pdf                                  # Guía oficial del laboratorio (UNSAAC)
├── README.md                                       # Documentación técnica consolidada
├── requirements.txt                                # Lista de dependencias (opencv, scikit-image, etc.)
├── .gitignore                                      # Filtro para archivos auxiliares
├── ruido.png                                       # Imagen de entrada para Binarización
├── 0a85e62973f2bcf6.jpg                            # Imagen de entrada para Segmentación (Oso)
├── 85-img-00041-00127.jpg                          # Imagen médica complementaria (TAC)
│
├── colab/                                          # Entorno para Google Colab (UN SOLO ARCHIVO)
│   ├── Practica05_Binarizacion_y_Segmentacion.ipynb # Cuaderno ÚNICO con salidas y gráficos base64
│   ├── ruido.png                                   # Recurso de ejecución autónoma
│   ├── 0a85e62973f2bcf6.jpg                        # Recurso de ejecución autónoma
│   └── 85-img-00041-00127.jpg                      # Recurso de ejecución autónoma
│
├── latex/                                          # Código fuente y compilación del informe
│   ├── main.tex                                    # Documento LaTeX formal UNSAAC
│   ├── main.pdf                                    # INFORME TÉCNICO CONSOLIDADO (15 páginas, 36 MB)
│   └── img/                                        # Capturas individuales amplias y mosaicos
│       ├── escudo.png                              # Escudo oficial UNSAAC
│       ├── fig01_original_ruido.png                # Imagen original amplia (manuscrito)
│       ├── fig02_otsu_binarizacion.png             # Binarización Otsu amplia (muestra fallo de sombra)
│       ├── fig03_adaptativa_w11.png                # Adaptativa W=11 amplia (muestra detalle y salpicadura)
│       ├── fig04_adaptativa_w31.png                # Adaptativa W=31 amplia (muestra trazo limpio)
│       ├── fig05_mosaico_binarizacion_2x2.png      # Mosaico oficial 2x2
│       ├── fig06_histograma_otsu.png               # Histograma con T*=150 y barras de clases
│       ├── fig07_zoom_letras_binarizacion.png      # Recorte ampliado de trazos caligráficos
│       ├── fig08_original_oso.png                  # Imagen original del oso amplia
│       ├── fig09_marcadores_watershed.png          # Transformada de distancia y semillas morfológicas
│       ├── fig10_felzenszwalb_fronteras.png        # Felzenszwalb con fronteras rojas amplias
│       ├── fig11_felzenszwalb_regiones.png         # Felzenszwalb mapa de color promedio
│       ├── fig12_slic_fronteras.png                # SLIC con superpíxeles verdes amplios
│       ├── fig13_slic_regiones.png                 # SLIC mapa de color promedio CIELAB
│       ├── fig14_watershed_fronteras.png           # Watershed con diques de inundación amplios
│       ├── fig15_watershed_regiones.png            # Watershed mapa de macro-regiones
│       ├── fig16_comparativa_segmentacion.png      # Mosaico comparativo de segmentación
│       ├── fig17_metricas_cuadro1.png              # Gráficos de barras del Cuadro 1
│       └── fig18_distribucion_tamanos.png          # Histogramas de tamaños de región
│
└── python/                                         # Scripts modulares y reproducibles
    ├── practica05_01_binarizacion.py               # Código funcional del Ejercicio 1
    ├── practica05_02_segmentacion.py               # Código funcional del Ejercicio 2
    └── generar_figuras_informe.py                  # Generador de figuras de alta resolución
```

---

## 3. Cuadro 1 Oficial de Resultados (Segmentación)

| N.° | Algoritmo Elegido | Parámetros / Inicialización | N.° Regiones | Tiempo (ms) | Calidad / Observaciones Técnicas |
|:---:|:---|:---|:---:|:---:|:---|
| **1** | **Felzenszwalb & Huttenlocher** | `scale=200`, $\sigma=0.8$, `min_size=100` | **477** | **1051.4** | Fronteras orgánicas e irregulares; excelente adaptación a texturas naturales y pelaje. |
| **2** | **SLIC (Superpixels)** | `n_segments=300`, `compactness=20.0`, $\sigma=1.0$ | **277** | **780.0** | Superpíxeles regulares cuasi-hexagonales; alta compacidad y excelente adherencia a bordes. |
| **3** | **Watershed Morfológico** | Marcadores Otsu + Transformada Distancia | **2** | **27.3** | Fronteras continuas y cerradas en crestas de gradiente; ultra-rápido pero crítico a semillas. |

---

## 4. Instrucciones de Uso

### Ejecución de Scripts en Python
```bash
# 1. Binarización
python python/practica05_01_binarizacion.py

# 2. Segmentación con los 3 algoritmos
python python/practica05_02_segmentacion.py

# 3. Generar todas las figuras individuales en alta resolución para el informe
python python/generar_figuras_informe.py
```

### Compilación del Informe LaTeX
```bash
cd latex
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
