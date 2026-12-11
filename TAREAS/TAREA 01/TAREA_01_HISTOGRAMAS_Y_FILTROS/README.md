# Tarea 01: Histogramas, Ecualización y Filtrado Espacial Matricial

**Universidad Nacional de San Antonio Abad del Cusco (UNSAAC)**  
**Facultad de Ingeniería Eléctrica, Electrónica, Informática y Mecánica**  
**Escuela Profesional de Ingeniería Informática y de Sistemas**  
**Asignatura:** Visión por Computador  
**Presentado por:** Noe Franklin Choquenaira Quispe  
**Semestre:** 2026-II  

---

## 📂 Archivos del Proyecto

- **`documento_resolucion.pdf`**: Documento final de 17 páginas compilado en PDF, listo para presentación, con:
  - Portada oficial con el escudo de la UNSAAC y datos del estudiante.
  - Índice temático compacto de una sola página.
  - Enunciados en tarjetas estilizadas (`tcolorbox`).
  - **Estructuración estricta por incisos** respondiendo directamente a las preguntas de la tarea (**a**, **b**, **c**...).
  - **Sin números de ecuación a la derecha** (`(1)`, `(12)`, `(20)` eliminados para una lectura limpia).
  - Bloques de código Python y gráficas analíticas integradas por ejercicio.
- **`documento_resolucion.tex`**: Código fuente en LaTeX (`pdflatex` compatible con MiKTeX y TeX Live) completamente modular.
- **`generar_graficos_y_verificacion.py`**: Script en Python que ejecuta las operaciones matriciales y exporta los gráficos en alta resolución (200 DPI).
- **`img/`**:
  - `escudo.png`: Escudo oficial de la UNSAAC.
  - `ejercicio1_resultado.png`: Matriz e histograma uniforme 4x4.
  - `ejercicio2_ecualizacion.png`: Comparación de histogramas original vs ecualizado y curva CDF.
  - `ejercicio3_pasabajo.png`: Suavizado Promedio vs Gaussiano 3x3 en matriz 5x5.
  - `ejercicio4_pasaalto.png`: Detección de borde horizontal con Laplaciano y Sobel Gy.
  - `ejercicio5_pasabanda.png`: Estructura anular 5x5 y respuestas en el centro.
  - `ejercicio6_integrador.png`: Comparativa de las 6 transformaciones del Ejercicio Integrador 3.
  - `ejercicio6_perfiles.png`: Perfiles transversales de intensidad en fila central $x=2$.

---

## 📌 Guía de Ejercicios y Solución por Incisos

### Ejercicio 1 (Matriz $4 \times 4$)
- **a) Histograma $h(r_k)$:** $h(0)=4, h(1)=4, h(2)=4, h(3)=4$ ($\sum n_k = 16$).
- **b) Frecuencia relativa $p(r_k)$:** $p(r_k) = \frac{4}{16} = 0.25$ para $k \in \{0, 1, 2, 3\}$.

### Ejercicio 2 (Matriz $5 \times 5$, $L=8$)
- **a) Histograma y CDF:**
  - $n_k = [3, 7, 9, 5, 1, 0, 0, 0]$
  - $p(r_k) = [0.12, 0.28, 0.36, 0.20, 0.04, 0, 0, 0]$
  - $\text{CDF}(r_k) = [0.12, 0.40, 0.76, 0.96, 1.00, 1.00, 1.00, 1.00]$
- **b) Transformación $s_k = 7 \cdot \text{CDF}(r_k)$:**
  - $s_0 = \text{round}(0.84) = 1$
  - $s_1 = \text{round}(2.80) = 3$
  - $s_2 = \text{round}(5.32) = 5$
  - $s_3 = \text{round}(6.72) = 7$
  - $s_4 = \text{round}(7.00) = 7$
- **c) Imagen ecualizada $I_{eq}$:**
  $$\begin{pmatrix}
  1 & 1 & 3 & 3 & 5 \\
  1 & 3 & 3 & 5 & 5 \\
  3 & 3 & 5 & 5 & 7 \\
  3 & 5 & 5 & 7 & 7 \\
  5 & 5 & 7 & 7 & 7
  \end{pmatrix}$$

### Ejercicio 3 (Matriz $5 \times 5$, Filtros Pasa Bajo)
- **a) Filtro promedio $3 \times 3$ en $(1, 1)$ y $(2, 2)$:**
  - $g(1, 1) = \frac{36}{9} = \mathbf{4.0}$
  - $g(2, 2) = \frac{81}{9} = \mathbf{9.0}$
- **b) Filtro Gaussiano $3 \times 3$:**
  - $g(1, 1) = \frac{81}{16} = \mathbf{5.0625} \approx \mathbf{5.1}$
  - $g(2, 2) = \frac{144}{16} = \mathbf{9.0}$
- **c) Efecto en los bordes:**
  - El centro homogéneo permanece intacto ($9.0$).
  - En esquinas y bordes se produce atenuación y difuminado. El promedio degrada más ($4.0$) que el Gaussiano ($5.0625$), el cual conserva mejor la identidad del píxel central ($25\%$).

### Ejercicio 4 (Matriz $4 \times 4$, Filtros Pasa Alto)
- **a) Laplaciano 4-vecinos en $(2, 1)$ y $(2, 2)$:**
  - $g_{\text{Lap}} = 4(100) - (5 + 100 + 100 + 100) = \mathbf{95}$
- **b) Sobel vertical $G_y$ en $(2, 1)$ y $(2, 2)$:**
  - $g_y = (-20) + 0 + 400 = \mathbf{380}$
- **c) Comparación y justificación:**
  - Sobel es 4 veces más sensible ($380 / 95 = 4.0$), es direccional respecto al gradiente vertical y contiene suavizado ortogonal $[1, 2, 1]$.

### Ejercicio 5 (Filtro Pasa Banda $5 \times 5$)
- **a) Respuesta en el centro $(2, 2)$:**
  - Con kernel $w_{BP}$: $\frac{8 \times 100}{25} = \mathbf{32.0}$
  - Por diferencia de promedios ($PB_{3\times3} - PB_{5\times5}$): $88.89 - 32.00 = \mathbf{56.89}$
- **b) Comparación con pasa bajo:**
  - Promedio $5 \times 5$: $32.0$ | Promedio $3 \times 3$: $88.89$ | Gaussiano $3 \times 3$: $75.0$
- **c) Realce del contorno:**
  - Sintoniza con la frecuencia espacial intermedia del anillo y cancela el fondo plano continuo (ganancia DC cero).

### Ejercicio 6 (Ejercicio Integrador 3: Análisis Comparativo)
- **a) Histograma:** $h(0)=15$ ($60\%$), $h(255)=10$ ($40\%$).
- **b) Ecualización:** $s_0 = 153$, $s_{255} = 255$. Contraste cae de $255 \to 102$.
- **c) Pasa bajo:** Escalón discontinuo difuminado a rampa continua $[0, 0, 85, 170, 170]$.
- **d) Pasa alto:** Sobel $G_x = 1020$ y cruce por cero de $-255$ a $+255$, ubicando el borde en $y = 2.5$.
- **e) Pasa banda:** Respuesta focalizada exclusivamente en la franja de transición.
- **f) Síntesis:** Tabla comparativa de aportes y dominios.

---

## 🛠️ Recompilación

```bash
pdflatex -interaction=nonstopmode documento_resolucion.tex
pdflatex -interaction=nonstopmode documento_resolucion.tex
```
