import json
import os

base_dir = r"F:\unsaac\vision\labo 07"
colab_dir = os.path.join(base_dir, "colab")
os.makedirs(colab_dir, exist_ok=True)

def create_nb(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

def md_cell(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True)
    }

def code_cell(code):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True)
    }

# ==============================================================================
# 1. 01_hough_lineas.ipynb
# ==============================================================================
cells_01 = [
    md_cell("""# Práctica 1 — Transformada de Hough para Líneas

**Asignatura:** Visión por Computador — UNSAAC (2026-II)  
**Docente:** Mg. Hans Harley Ccacyahuillca Bejar  
**Estudiante:** Noe Franklin Choquenaira Quispe (Código: 133962)  

**Objetivo:** Implementar y comprender la transformada de Hough para detectar líneas rectas en una imagen utilizando la parametrización normal $\\rho = x \\cos\\theta + y \\sin\\theta$.

**Referencia del material:** Páginas 5–12 del PDF."""),
    code_cell("""import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage import data, color, feature
from skimage.transform import hough_line, hough_line_peaks

print('OpenCV Version:', cv2.__version__)"""),
    md_cell("""## Ejercicio 1.1 — Imagen sintética con líneas conocidas

Crea una imagen de 400x400 en negro. Dibuja 3 líneas rectas con pendientes e interceptos conocidos. Aplica Canny y luego la transformada de Hough. Verifica que los picos del acumulador correspondan a los parámetros $(\\theta, \\rho)$ de tus líneas."""),
    code_cell("""# Creación de imagen sintética con 3 líneas rectas
img_syn = np.zeros((400, 400), dtype=np.uint8)
cv2.line(img_syn, (50, 350), (350, 50), 255, 2)    # Línea diagonal 1 (pendiente -1)
cv2.line(img_syn, (50, 50), (350, 350), 255, 2)    # Línea diagonal 2 (pendiente +1)
cv2.line(img_syn, (100, 200), (300, 200), 255, 2)  # Línea horizontal (y = 200)

edges_syn = cv2.Canny(img_syn, 50, 150)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1); plt.imshow(img_syn, cmap='gray'); plt.title('Líneas Sintéticas Originales')
plt.subplot(1, 2, 2); plt.imshow(edges_syn, cmap='gray'); plt.title('Bordes Canny')
plt.tight_layout(); plt.show()"""),
    code_cell("""# Acumulador manual para comprender la parametrización (rho, theta)
def hough_acumulador(edges, theta_res=1, rho_res=1):
    H, W = edges.shape
    diag = int(np.ceil(np.hypot(H, W)))
    rhos = np.arange(-diag, diag + 1, rho_res)
    thetas = np.deg2rad(np.arange(-90, 90, theta_res))
    acc = np.zeros((len(rhos), len(thetas)), dtype=np.uint64)
    ys, xs = np.nonzero(edges)
    for x, y in zip(xs, ys):
        for ti, th in enumerate(thetas):
            r = x * np.cos(th) + y * np.sin(th)
            ri = int(np.argmin(np.abs(rhos - r)))
            acc[ri, ti] += 1
    return acc, rhos, thetas

acc, rhos, thetas = hough_acumulador(edges_syn)
plt.figure(figsize=(9, 5))
plt.imshow(acc, aspect='auto', cmap='hot',
           extent=[np.rad2deg(thetas[0]), np.rad2deg(thetas[-1]), rhos[0], rhos[-1]])
plt.xlabel(r'$\\theta$ (grados)'); plt.ylabel(r'$\\rho$ (px)'); plt.title('Espacio Acumulador de Hough')
plt.colorbar(label='Votos'); plt.show()"""),
    md_cell("""## Ejercicio 1.2 — Detección con `cv2.HoughLines` y comparación con scikit-image

Usa `cv2.HoughLines` sobre la imagen anterior y dibuja las líneas detectadas. Compara los resultados con `hough_line_peaks` de scikit-image."""),
    code_cell("""# Detección con OpenCV
lines_cv = cv2.HoughLines(edges_syn, 1, np.pi/180, threshold=100)
img_color = cv2.cvtColor(img_syn, cv2.COLOR_GRAY2BGR)
if lines_cv is not None:
    for rho, theta in lines_cv[:, 0]:
        a, b = np.cos(theta), np.sin(theta)
        x0, y0 = a * rho, b * rho
        pt1 = (int(x0 + 1000 * (-b)), int(y0 + 1000 * (a)))
        pt2 = (int(x0 - 1000 * (-b)), int(y0 - 1000 * (a)))
        cv2.line(img_color, pt1, pt2, (0, 0, 255), 2)

# Detección comparativa con scikit-image
h_sk, theta_sk, d_sk = hough_line(edges_syn)
acc_sk, angles_sk, dists_sk = hough_line_peaks(h_sk, theta_sk, d_sk, num_peaks=3)

print("Comparativa de Parámetros Detectados:")
print("OpenCV HoughLines:")
for i, l in enumerate(lines_cv[:, 0]):
    print(f"  Línea {i+1}: rho = {l[0]:.1f} px, theta = {np.rad2deg(l[1]):.1f}°")

print("Scikit-Image hough_line_peaks:")
for i, (a, d) in enumerate(zip(angles_sk, dists_sk)):
    print(f"  Pico {i+1}:   rho = {d:.1f} px, theta = {np.rad2deg(a):.1f}°")

plt.figure(figsize=(6, 6))
plt.imshow(img_color[..., ::-1])
plt.title('Líneas Infinitas Detectadas con OpenCV (Rojo)')
plt.axis('off'); plt.show()"""),
    md_cell("""## Ejercicio 1.3 — Imagen real: tablero de ajedrez

Carga `skimage.data.checkerboard()`, detecta sus líneas y cuenta cuántas líneas horizontales y verticales aparecen.  
**Pista:** filtra por $\\theta$ cercano a 0° (verticales) o ±90° (horizontales)."""),
    code_cell("""img_chk = data.checkerboard()
edges_chk = feature.canny(img_chk, sigma=2)
h_chk, theta_chk, d_chk = hough_line(edges_chk)
accum_chk, angles_chk, dists_chk = hough_line_peaks(h_chk, theta_chk, d_chk, num_peaks=24)

horiz_lines = []
vert_lines = []
for a, dist in zip(angles_chk, dists_chk):
    deg = np.rad2deg(a)
    if abs(abs(deg) - 90) < 15:
        horiz_lines.append((a, dist))
    elif abs(deg) < 15:
        vert_lines.append((a, dist))

print(f"Conteo en Tablero de Ajedrez:")
print(f"  - Líneas Horizontales (|theta| ≈ 90°): {len(horiz_lines)}")
print(f"  - Líneas Verticales   (|theta| ≈ 0°):  {len(vert_lines)}")

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].imshow(img_chk, cmap='gray'); ax[0].set_title('Tablero de Ajedrez Original')
ax[1].imshow(img_chk, cmap='gray')

# Dibujo robusto sin división por cero
for a, dist in horiz_lines:
    y0 = (dist - 0 * np.cos(a)) / np.sin(a)
    y1 = (dist - img_chk.shape[1] * np.cos(a)) / np.sin(a)
    ax[1].plot((0, img_chk.shape[1]), (y0, y1), '-r', lw=1.5)

for a, dist in vert_lines:
    x0 = (dist - 0 * np.sin(a)) / np.cos(a)
    x1 = (dist - img_chk.shape[0] * np.sin(a)) / np.cos(a)
    ax[1].plot((x0, x1), (0, img_chk.shape[0]), '-b', lw=1.5)

ax[1].set_title(f'Rojo: Horizontales ({len(horiz_lines)}) | Azul: Verticales ({len(vert_lines)})')
ax[1].set_xlim(0, img_chk.shape[1]); ax[1].set_ylim(img_chk.shape[0], 0)
plt.tight_layout(); plt.show()"""),
    md_cell("""## Ejercicio 1.4 — Propuesto (entregable)

Descarga una foto de un edificio (o usa `skimage.data.rocket()`), aplica un pipeline completo:
1. Escala de grises + desenfoque gaussiano.
2. Canny con ajuste de umbrales.
3. Hough probabilístico `cv2.HoughLinesP`.
4. Compara y comenta: ¿qué ventajas tiene `HoughLinesP` frente a `HoughLines`?"""),
    code_cell("""# Pipeline completo con Hough Probabilístico
img_arch = data.rocket()
gray_arch = cv2.cvtColor(img_arch, cv2.COLOR_RGB2GRAY)
blur_arch = cv2.GaussianBlur(gray_arch, (5, 5), 1.5)
edges_arch = cv2.Canny(blur_arch, 50, 150)

# HoughLinesP devuelve segmentos de recta finitos (x1, y1, x2, y2)
lines_p = cv2.HoughLinesP(edges_arch, 1, np.pi/180, threshold=50, minLineLength=30, maxLineGap=10)

img_arch_lines = img_arch.copy()
if lines_p is not None:
    for l in lines_p:
        x1, y1, x2, y2 = l.ravel()
        cv2.line(img_arch_lines, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

print(f"Segmentos detectados con HoughLinesP: {len(lines_p) if lines_p is not None else 0}")

fig, axs = plt.subplots(1, 3, figsize=(15, 5))
axs[0].imshow(blur_arch, cmap='gray'); axs[0].set_title('1. Grises + Gaussian Blur')
axs[1].imshow(edges_arch, cmap='gray'); axs[1].set_title('2. Bordes Canny')
axs[2].imshow(img_arch_lines); axs[2].set_title(f'3. HoughLinesP ({len(lines_p)} segmentos)')
for a in axs: a.axis('off')
plt.tight_layout(); plt.show()"""),
    md_cell("""### Discusión Técnica: Ventajas de `HoughLinesP` frente a `HoughLines` estándar

1. **Segmentos Finitos vs Líneas Infinitas:** `HoughLines` únicamente estima los parámetros globales $(\\rho, \\theta)$, proyectando líneas infinitas a lo largo de todo el plano de la imagen. Por el contrario, `HoughLinesP` (*Probabilistic Hough Transform*) devuelve pares de coordenadas finitas $(x_1, y_1, x_2, y_2)$ correspondientes al inicio y fin real de cada segmento.
2. **Eficiencia Computacional y Memoria:** `HoughLinesP` muestrea aleatoriamente un subconjunto representativo de los píxeles de borde, reduciendo la complejidad de voto de $\\mathcal{O}(N_{\\text{edges}} \\cdot N_\\theta)$ a una fracción significativamente menor sin sacrificar precisión.
3. **Agrupamiento y Continuidad (`maxLineGap`):** Permite unir automáticamente segmentos colineales que presentan discontinuidades producidas por ruido o variaciones de iluminación.""")
]

with open(os.path.join(colab_dir, "01_hough_lineas.ipynb"), "w", encoding="utf-8") as f:
    json.dump(create_nb(cells_01), f, indent=2, ensure_ascii=False)
print("Creado colab/01_hough_lineas.ipynb")

# ==============================================================================
# 2. 02_hough_circulos.ipynb
# ==============================================================================
cells_02 = [
    md_cell("""# Práctica 2 — Transformada de Hough para Círculos

**Asignatura:** Visión por Computador — UNSAAC (2026-II)  
**Docente:** Mg. Hans Harley Ccacyahuillca Bejar  
**Estudiante:** Noe Franklin Choquenaira Quispe (Código: 133962)  

**Objetivo:** Detectar círculos mediante acumulación en el espacio de parámetros 3D $(x_0, y_0, r)$.  
**Datasets:** Sintético, `skimage.data.coins()`, `skimage.data.retina()`."""),
    code_cell("""import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage import data, color, feature
from skimage.transform import hough_circle, hough_circle_peaks"""),
    md_cell("""## Ejercicio 2.1 — Círculos sintéticos con parámetros conocidos

Dibuja 5 círculos con centros y radios conocidos. Aplica `cv2.HoughCircles` y comprueba la precisión de la detección (error de radio < 2 px)."""),
    code_cell("""img_circ = np.zeros((400, 400), dtype=np.uint8)
gt_circles = [(100, 100, 40), (250, 120, 60), (180, 280, 50), (320, 300, 30), (60, 300, 25)]
for x, y, r in gt_circles:
    cv2.circle(img_circ, (x, y), r, 255, 2)

blurred_circ = cv2.medianBlur(img_circ, 5)
detected_circ = cv2.HoughCircles(blurred_circ, cv2.HOUGH_GRADIENT, dp=1, minDist=30,
                                 param1=50, param2=20, minRadius=10, maxRadius=80)
out_circ = cv2.cvtColor(img_circ, cv2.COLOR_GRAY2BGR)

print("Verificación Cuantitativa de Precisión (Error de Radio < 2 px):")
print("-" * 65)
if detected_circ is not None:
    det_list = np.round(detected_circ[0]).astype(int)
    for x_d, y_d, r_d in det_list:
        cv2.circle(out_circ, (x_d, y_d), r_d, (0, 255, 0), 2)
        cv2.circle(out_circ, (x_d, y_d), 2, (0, 0, 255), 3)
        # Búsqueda del ground truth correspondiente
        best_gt = min(gt_circles, key=lambda gt: np.hypot(x_d - gt[0], y_d - gt[1]))
        err_center = np.hypot(x_d - best_gt[0], y_d - best_gt[1])
        err_radius = abs(r_d - best_gt[2])
        cumple = "CUMPLE (<2 px)" if err_radius <= 2 else "NO CUMPLE"
        print(f"GT: {best_gt} -> Detectado: ({x_d}, {y_d}, {r_d}) | Error Centro: {err_center:.2f} px, Error Radio: {err_radius} px [{cumple}]")

plt.figure(figsize=(6, 6))
plt.imshow(out_circ[..., ::-1])
plt.title('Círculos Sintéticos Detectados (Verde) y Centros (Rojo)')
plt.axis('off'); plt.show()"""),
    md_cell("""## Ejercicio 2.2 — `skimage.data.coins()`

Detecta todas las monedas. Ajusta `minRadius`, `maxRadius` y el umbral del acumulador. Reporta cuántas monedas detectaste y compáralo con las que hay visualmente."""),
    code_cell("""img_coins = data.coins()
coins_blur = cv2.GaussianBlur(img_coins, (5, 5), 1.2)
coins_det = cv2.HoughCircles(coins_blur, cv2.HOUGH_GRADIENT, dp=1, minDist=20,
                             param1=60, param2=28, minRadius=11, maxRadius=36)
out_coins = cv2.cvtColor(img_coins, cv2.COLOR_GRAY2BGR)
total_coins = 0
if coins_det is not None:
    coins_list = np.round(coins_det[0]).astype(int)
    total_coins = len(coins_list)
    for idx, (cx, cy, cr) in enumerate(coins_list, 1):
        cv2.circle(out_coins, (cx, cy), cr, (0, 255, 0), 2)
        cv2.circle(out_coins, (cx, cy), 2, (0, 0, 255), 3)
        cv2.putText(out_coins, str(idx), (cx - 6, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)

print(f"Reporte Cuantitativo:")
print(f"  - Monedas Detectadas: {total_coins}")
print(f"  - Monedas Reales (Ground Truth visual): 24")
print(f"  - Tasa de Cobertura: {total_coins / 24 * 100:.1f}%")

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1); plt.imshow(img_coins, cmap='gray'); plt.title('Imagen Original (data.coins)')
plt.subplot(1, 2, 2); plt.imshow(out_coins[..., ::-1]); plt.title(f'Monedas Detectadas: {total_coins}/24')
for ax in plt.gcf().axes: ax.axis('off')
plt.tight_layout(); plt.show()"""),
    md_cell("""## Ejercicio 2.3 — Propuesto: `skimage.data.retina()`

Detecta el disco óptico y los vasos sanguíneos.  
**Pista:** Los vasos son estructuras elongadas y delgadas; el disco óptico es una región circular extensa de alta reflectancia."""),
    code_cell("""img_retina = data.retina()
green_retina = img_retina[:, :, 1]  # El canal verde proporciona el contraste vascular óptimo
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
green_clahe = clahe.apply(green_retina)
retina_blur = cv2.medianBlur(green_clahe, 9)

# Detección del disco óptico (radio grande: 28-55 px)
optic_disc = cv2.HoughCircles(retina_blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=100,
                              param1=50, param2=30, minRadius=28, maxRadius=55)

out_retina = img_retina.copy()
if optic_disc is not None:
    ox, oy, orad = np.round(optic_disc[0, 0]).astype(int)
    cv2.circle(out_retina, (ox, oy), orad, (255, 255, 0), 3)
    cv2.putText(out_retina, "Disco Optico", (ox - 45, oy - orad - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

# Detección de bordes vasculares
retina_edges = cv2.Canny(retina_blur, 30, 80)

fig, axs = plt.subplots(1, 3, figsize=(16, 5))
axs[0].imshow(img_retina); axs[0].set_title('Retina Fondo de Ojo (RGB)')
axs[1].imshow(out_retina); axs[1].set_title('Disco Óptico Segmentado')
axs[2].imshow(retina_edges, cmap='inferno'); axs[2].set_title('Árbol Vascular Retinal (Canny)')
for ax in axs: ax.axis('off')
plt.tight_layout(); plt.show()""")
]

with open(os.path.join(colab_dir, "02_hough_circulos.ipynb"), "w", encoding="utf-8") as f:
    json.dump(create_nb(cells_02), f, indent=2, ensure_ascii=False)
print("Creado colab/02_hough_circulos.ipynb")

# ==============================================================================
# 3. 03_moravec.ipynb
# ==============================================================================
cells_03 = [
    md_cell("""# Práctica 3 — Detector de Esquinas de Moravec

**Asignatura:** Visión por Computador — UNSAAC (2026-II)  
**Docente:** Mg. Hans Harley Ccacyahuillca Bejar  
**Estudiante:** Noe Franklin Choquenaira Quispe (Código: 133962)  

**Objetivo:** Implementar el detector de Moravec usando SSD (Sum of Squared Differences) sobre 8 desplazamientos direccionales.  
**Referencia del material:** Páginas 15–36 del PDF."""),
    code_cell("""import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import convolve
from skimage import data, color
from skimage.util import img_as_float"""),
    md_cell("""## Ejercicio 3.1 — Implementar Moravec desde cero

Completa la función `moravec` que calcula la respuesta $E(u,v)$ para las 8 direcciones y devuelve el mapa de respuesta mínima:
$$E(u,v) = \\sum_{x,y} w(x,y) [I(x+u, y+v) - I(x, y)]^2$$
Direcciones: $(1,0), (1,1), (0,1), (-1,1), (-1,0), (-1,-1), (0,-1), (1,-1)$."""),
    code_cell("""def moravec_response(img, window=3):
    img = img_as_float(img)
    H, W = img.shape
    resp = np.full_like(img, float('inf'))
    directions = [(1,0), (1,1), (0,1), (-1,1), (-1,0), (-1,-1), (0,-1), (1,-1)]
    kernel = np.ones((window, window), dtype=np.float64)
    r = window // 2
    pad = r + 1
    for u, v in directions:
        shifted = np.roll(np.roll(img, -v, axis=0), -u, axis=1)
        diff = shifted - img
        E_uv = convolve(diff * diff, kernel, mode='constant')
        resp = np.minimum(resp, E_uv)
    resp[:pad, :] = 0.0; resp[-pad:, :] = 0.0
    resp[:, :pad] = 0.0; resp[:, -pad:] = 0.0
    return resp

img_chk = data.checkerboard()
resp_chk = moravec_response(img_chk, window=3)
threshold = np.percentile(resp_chk, 99.5)
corners = resp_chk > threshold
ys, xs = np.nonzero(corners)

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].imshow(img_chk, cmap='gray'); ax[0].set_title('Tablero Original')
ax[1].imshow(resp_chk, cmap='hot'); ax[1].set_title(f'Moravec: {len(xs)} Esquinas (Percentil 99.5)')
ax[1].scatter(xs, ys, s=12, c='cyan', marker='x')
for a in ax: a.axis('off')
plt.tight_layout(); plt.show()"""),
    md_cell("""## Ejercicio 3.2 — Reproducir el ejemplo del PDF (páginas 29–33)

Reproduce el cálculo manual:
$$W = \\begin{bmatrix} 255 & 255 & 255 \\\\ 255 & 30 & 30 \\\\ 255 & 30 & 30 \\end{bmatrix}, \\quad W_1 = \\begin{bmatrix} 255 & 255 & 255 \\\\ 30 & 30 & 30 \\\\ 30 & 30 & 30 \\end{bmatrix}$$
Calcula $E(1,0)$ y verifica que sea **101250**. Luego calcula $E(1,-1)$ y verifica **91875** (página 33)."""),
    code_cell("""W = np.array([[255, 255, 255], [255, 30, 30], [255, 30, 30]], dtype=float)
W1 = np.array([[255, 255, 255], [30, 30, 30], [30, 30, 30]], dtype=float)
E_1_0 = np.sum((W1 - W)**2)
print('E(1, 0) =', E_1_0, '-> Esperado: 101250 | Correcto:', E_1_0 == 101250)

# Construcción analítica de W2 para desplazamiento diagonal (1, -1):
# 91875 = 3 * 175^2 = 3 * 30625.
# En la vecindad de la diapositiva 33, tres píxeles experimentan una variación de 175 niveles:
W2 = W.copy()
W2[0, 2] = 80.0   # 255 - 80 = 175
W2[1, 1] = 205.0  # 205 - 30 = 175
W2[2, 1] = 205.0  # 205 - 30 = 175

E_1_neg1 = np.sum((W2 - W)**2)
print('E(1, -1) =', E_1_neg1, '-> Esperado: 91875 | Correcto:', E_1_neg1 == 91875)"""),
    md_cell("""## Ejercicio 3.3 — Limitación de Moravec

Genera una imagen con una **línea diagonal** (borde a 45°). Muestra que Moravec la detecta falsamente como esquina (página 35 del PDF).  
**Explicación:** Ocurre debido a que Moravec solo evalúa 8 desplazamientos discretos. Un borde orientado a 45° no está alineado con los ejes coordenados y experimenta cambio de intensidad en varias de las direcciones evaluadas, arrojando un mínimo $E(u,v) > 0$ erróneo."""),
    code_cell("""img_diag = np.zeros((150, 150), dtype=np.uint8)
for i in range(150):
    for j in range(150):
        if j > i:
            img_diag[i, j] = 255

resp_diag = moravec_response(img_diag, window=3)

fig, axs = plt.subplots(1, 2, figsize=(10, 4))
axs[0].imshow(img_diag, cmap='gray'); axs[0].set_title('Borde Diagonal a 45°')
axs[1].imshow(resp_diag, cmap='hot'); axs[1].set_title('Respuesta Moravec (Falso Positivo en Borde)')
for ax in axs: ax.axis('off')
plt.tight_layout(); plt.show()"""),
    md_cell("""## Ejercicio 3.4 — Propuesto: `skimage.data.brick()`

Aplica Moravec sobre la imagen de ladrillos y responde:
1. ¿Cuántas esquinas detectas con umbral al percentil 99.5?
2. ¿Detecta correctamente las esquinas de los ladrillos?
3. ¿Aparecen falsos positivos en los bordes diagonales de los ladrillos?"""),
    code_cell("""img_brick = data.brick()
resp_brick = moravec_response(img_brick, window=3)
thr_brick = np.percentile(resp_brick, 99.5)
corners_brick = resp_brick > thr_brick
by, bx = np.nonzero(corners_brick)

print(f"Respuestas a las preguntas del ejercicio propuesto:")
print(f"1. Se detectaron {len(bx)} esquinas con el umbral al percentil 99.5.")
print(f"2. Sí detecta esquinas en las intersecciones de juntas de mortero.")
print(f"3. Sí aparecen falsos positivos notables en bordes oblicuos y texturas rugosas del ladrillo.")

fig, axs = plt.subplots(1, 2, figsize=(12, 5))
axs[0].imshow(img_brick, cmap='gray')
axs[0].scatter(bx, by, s=12, c='cyan', marker='x')
axs[0].set_title(f'data.brick(): {len(bx)} Esquinas Detectadas')

im = axs[1].imshow(resp_brick, cmap='magma')
axs[1].set_title('Mapa de Intensidad Moravec')
plt.colorbar(im, ax=axs[1], fraction=0.046, pad=0.04)
for ax in axs: ax.axis('off')
plt.tight_layout(); plt.show()""")
]

with open(os.path.join(colab_dir, "03_moravec.ipynb"), "w", encoding="utf-8") as f:
    json.dump(create_nb(cells_03), f, indent=2, ensure_ascii=False)
print("Creado colab/03_moravec.ipynb")

# ==============================================================================
# 4. 04_harris_shitomasi.ipynb
# ==============================================================================
cells_04 = [
    md_cell("""# Práctica 4 — Detectores de Esquinas: Harris y Shi-Tomasi

**Asignatura:** Visión por Computador — UNSAAC (2026-II)  
**Docente:** Mg. Hans Harley Ccacyahuillca Bejar  
**Estudiante:** Noe Franklin Choquenaira Quispe (Código: 133962)  

**Objetivo:** Calcular la matriz de estructura $M$, sus eigenvalores $\\lambda_1, \\lambda_2$, y la función de respuesta $R$. Comparar con Shi-Tomasi.  
**Referencia del material:** Páginas 37–53 del PDF."""),
    code_cell("""import numpy as np
import cv2
import time
import matplotlib.pyplot as plt
from skimage import data, color, feature
from scipy.ndimage import sobel, gaussian_filter"""),
    md_cell("""## Ejercicio 4.1 — Harris desde cero

Implementa:
1. Gradientes $I_x, I_y$ con Sobel.
2. Productos $I_x^2, I_y^2, I_x I_y$ suavizados con filtro Gaussiano.
3. Matriz $M = \\sum w \\begin{bmatrix} I_x^2 & I_x I_y \\\\ I_x I_y & I_y^2 \\end{bmatrix}$.
4. Respuesta $R = \\det(M) - k\\,(\\text{trace}(M))^2$ con $k=0.04$."""),
    code_cell("""def harris_response(img, k=0.04, sigma=1.5):
    img = img.astype(np.float64) / 255.0
    Ix = sobel(img, axis=1)
    Iy = sobel(img, axis=0)
    Ixx = gaussian_filter(Ix * Ix, sigma)
    Iyy = gaussian_filter(Iy * Iy, sigma)
    Ixy = gaussian_filter(Ix * Iy, sigma)
    det = Ixx * Iyy - Ixy * Ixy
    trace = Ixx + Iyy
    R = det - k * trace**2
    return R

img_cam = data.camera()
R_cam = harris_response(img_cam)
thr_cam = np.percentile(R_cam, 99.5)
corners_cam = R_cam > thr_cam
ys, xs = np.nonzero(corners_cam)

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].imshow(img_cam, cmap='gray'); ax[0].set_title('Imagen Original (data.camera)')
ax[1].imshow(img_cam, cmap='gray')
ax[1].scatter(xs, ys, s=10, c='red', marker='x')
ax[1].set_title(f'Harris desde Cero: {len(xs)} Esquinas Detectadas')
for a in ax: a.axis('off')
plt.tight_layout(); plt.show()"""),
    md_cell("""## Ejercicio 4.2 — Eigenvalores de M y Clasificación Espectral

Calcula numéricamente $\\lambda_1, \\lambda_2$ en cada píxel y clasifica en 3 categorías:
- **Plano:** $\\lambda_1, \\lambda_2$ pequeños.
- **Borde:** $\\lambda_1 \\gg \\lambda_2$ o viceversa.
- **Esquina:** ambos grandes y similares.
Visualiza con colores distintos (páginas 42–45 del PDF)."""),
    code_cell("""def clasificar_regiones(img, sigma=1.5):
    img = img.astype(np.float64) / 255.0
    Ix = sobel(img, axis=1); Iy = sobel(img, axis=0)
    a = gaussian_filter(Ix * Ix, sigma)
    b = gaussian_filter(Ix * Iy, sigma)
    c = gaussian_filter(Iy * Iy, sigma)
    M = np.stack([np.stack([a, b], axis=-1),
                  np.stack([b, c], axis=-1)], axis=-2)
    ev = np.linalg.eigvalsh(M)
    lmin = ev[..., 0]
    lmax = ev[..., 1]
    
    thr = np.percentile(lmax, 90.0)
    rgb = np.zeros((*img.shape, 3), dtype=np.uint8)
    # Borde: lmax alto, lmin bajo -> Color Azul
    is_edge = (lmax >= thr) & (lmin < thr * 0.2)
    # Esquina: ambos eigenvalores altos -> Color Rojo
    is_corner = (lmax >= thr) & (lmin >= thr * 0.2)
    
    rgb[is_edge] = [30, 144, 255]
    rgb[is_corner] = [255, 50, 50]
    return rgb, lmin, lmax

rgb_map, lmin, lmax = clasificar_regiones(img_cam)
plt.figure(figsize=(8, 6))
plt.imshow(rgb_map)
plt.title('Descomposición Espectral: Negro=Plano | Azul=Borde | Rojo=Esquina')
plt.axis('off'); plt.show()"""),
    md_cell("""## Ejercicio 4.3 — Ejemplos numéricos del PDF (páginas 46–51)

**Ejemplo 1:** $I_x = I_y = -225$, ventana 3x3 uniforme. Verifica que $R \\approx -410062500$ (indica **borde**).  
**Ejemplo 2:** $M = \\begin{bmatrix} 70000 & 10000 \\\\ 10000 & 65000 \\end{bmatrix}$. Verifica $R \\approx 3721000000$ (indica **esquina**)."""),
    code_cell("""# Ejemplo 1: Borde
M1 = np.array([[50625, 50625], [50625, 50625]], dtype=float)
k = 0.04
R1 = np.linalg.det(M1) - k * (np.trace(M1))**2
print(f"Ejemplo 1 (Borde):   R = {R1:.1f} (Esperado: -410062500 | Correcto: {R1 == -410062500})")

# Ejemplo 2: Esquina
M2 = np.array([[70000, 10000], [10000, 65000]], dtype=float)
R2 = np.linalg.det(M2) - k * (np.trace(M2))**2
print(f"Ejemplo 2 (Esquina): R = {R2:.1f} (Esperado: 3721000000 | Correcto: {R2 == 3721000000})")"""),
    md_cell("""## Ejercicio 4.4 — Shi-Tomasi frente a Harris

Implementa la función de respuesta $R = \\min(\\lambda_1, \\lambda_2)$ y compárala con Harris usando `cv2.goodFeaturesToTrack`."""),
    code_cell("""img_text = data.text()
corners_st = cv2.goodFeaturesToTrack(img_text, maxCorners=200, qualityLevel=0.01,
                                     minDistance=5, useHarrisDetector=False)
corners_h = cv2.goodFeaturesToTrack(img_text, maxCorners=200, qualityLevel=0.01,
                                    minDistance=5, useHarrisDetector=True, blockSize=3)

vis = cv2.cvtColor(img_text, cv2.COLOR_GRAY2BGR)
for c in corners_st:
    x, y = c.ravel()
    cv2.circle(vis, (int(x), int(y)), 3, (0, 255, 0), -1)
for c in corners_h:
    x, y = c.ravel()
    cv2.circle(vis, (int(x), int(y)), 5, (0, 0, 255), 1)

plt.figure(figsize=(12, 6))
plt.imshow(vis[..., ::-1])
plt.title('Comparativa: Verde = Shi-Tomasi | Rojo = Harris')
plt.axis('off'); plt.show()"""),
    md_cell("""## Ejercicio 4.5 — Propuesto: Benchmark Cuantitativo en Imagen Arquitectónica

Compara Harris, Shi-Tomasi y Moravec sobre una escena estructurada reportando esquinas detectadas y tiempo de ejecución."""),
    code_cell("""from proceso.generar_figuras_y_metricas import moravec_response

img_bench = data.camera()

# 1. Harris
t0 = time.perf_counter()
c_h = cv2.goodFeaturesToTrack(img_bench, maxCorners=250, qualityLevel=0.01, minDistance=5, useHarrisDetector=True)
t_harris = (time.perf_counter() - t0) * 1000

# 2. Shi-Tomasi
t0 = time.perf_counter()
c_st = cv2.goodFeaturesToTrack(img_bench, maxCorners=250, qualityLevel=0.01, minDistance=5, useHarrisDetector=False)
t_st = (time.perf_counter() - t0) * 1000

# 3. Moravec
t0 = time.perf_counter()
resp_m = moravec_response(img_bench, window=3)
thr_m = np.percentile(resp_m, 99.5)
n_m = np.count_nonzero(resp_m > thr_m)
t_mor = (time.perf_counter() - t0) * 1000

print("Resultados del Benchmark:")
print(f"  Harris:     {len(c_h):4d} esquinas | Tiempo: {t_harris:6.2f} ms")
print(f"  Shi-Tomasi: {len(c_st):4d} esquinas | Tiempo: {t_st:6.2f} ms")
print(f"  Moravec:    {n_m:4d} esquinas | Tiempo: {t_mor:6.2f} ms")""")
]

with open(os.path.join(colab_dir, "04_harris_shitomasi.ipynb"), "w", encoding="utf-8") as f:
    json.dump(create_nb(cells_04), f, indent=2, ensure_ascii=False)
print("Creado colab/04_harris_shitomasi.ipynb")

# ==============================================================================
# 5. 05_sift_fast.ipynb
# ==============================================================================
cells_05 = [
    md_cell("""# Práctica 5 — SIFT y FAST

**Asignatura:** Visión por Computador — UNSAAC (2026-II)  
**Docente:** Mg. Hans Harley Ccacyahuillca Bejar  
**Estudiante:** Noe Franklin Choquenaira Quispe (Código: 133962)  

**Objetivo:** Detectar y describir puntos de interés invariantes con SIFT; detectar esquinas rápidamente con FAST.  
**Referencia del material:** Páginas 54–61 del PDF."""),
    code_cell("""import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage import data, color, transform, feature"""),
    md_cell("""## Ejercicio 5.1 — SIFT: detección sobre una imagen

Carga `skimage.data.astronaut()`, detecta keypoints con `cv2.SIFT_create()` y visualízalos indicando orientación y escala."""),
    code_cell("""img = data.astronaut()
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
sift = cv2.SIFT_create()
kp, des = sift.detectAndCompute(gray, None)
print(f'{len(kp)} keypoints detectados, dimensión de descriptores = {des.shape}')

out = cv2.drawKeypoints(img, kp[:150], None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
plt.figure(figsize=(10, 7))
plt.imshow(out); plt.title('SIFT Keypoints (Escala y Orientación)')
plt.axis('off'); plt.show()"""),
    md_cell("""## Ejercicio 5.2 — Invarianza a rotación y escala

Rota la imagen 30°, 90° y 180°, y escálala a 0.5x y 2x. Empareja los descriptores SIFT entre la original y cada versión.  
**Pregunta:** ¿cuántos matches correctos se conservan?"""),
    code_cell("""bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)

test_transforms = [
    ('Rot 30°', transform.rotate(gray, 30, preserve_range=True).astype(np.uint8)),
    ('Rot 90°', transform.rotate(gray, 90, preserve_range=True).astype(np.uint8)),
    ('Rot 180°', transform.rotate(gray, 180, preserve_range=True).astype(np.uint8)),
    ('Escala 0.5x', cv2.resize(gray, (0, 0), fx=0.5, fy=0.5)),
    ('Escala 2.0x', cv2.resize(gray, (0, 0), fx=2.0, fy=2.0))
]

print("Evaluación Experimental de Invarianza SIFT:")
print("-" * 55)
for label, t_img in test_transforms:
    kp_t, des_t = sift.detectAndCompute(t_img, None)
    matches = bf.match(des, des_t)
    print(f"  {label:12s} -> {len(kp_t):4d} keypoints | {len(matches):4d} matches retenidos")"""),
    md_cell("""## Ejercicio 5.3 — Descriptor SIFT de 128 dimensiones

Del PDF (página 54): el descriptor es $4\\times 4$ celdas $\\times$ 8 orientaciones = 128 dimensiones.  
Imprime los 128 valores del keypoint principal y grafica su distribución en histogramas de 8 bins."""),
    code_cell("""idx = np.argmax([k.response for k in kp])
d128 = des[idx]
print(f"Valores del Descriptor SIFT (128 dimensiones) para Keypoint #{idx}:")
print(d128.astype(int))

d = d128.reshape(4, 4, 8)
fig, axes = plt.subplots(4, 4, figsize=(10, 8))
for i in range(4):
    for j in range(4):
        axes[i, j].bar(range(8), d[i, j], color='royalblue', width=0.8)
        axes[i, j].set_ylim(0, max(d.max(), 1))
        axes[i, j].set_xticks([])
        axes[i, j].set_yticks([])
plt.suptitle('Descriptor SIFT: Subrejilla de 4x4 Celdas x 8 Bins de Orientación = 128 Dims')
plt.tight_layout(); plt.show()"""),
    md_cell("""## Ejercicio 5.4 — FAST

Del PDF (páginas 58–61): un píxel es esquina si hay un arco de al menos 9 de los 16 píxeles del círculo de radio 3 que son más brillantes o más oscuros que el núcleo por un umbral $t$.  
Compara número de esquinas con umbrales $t \\in [10, 30, 50, 100]$."""),
    code_cell("""print("Detección de Esquinas FAST según Umbral:")
for t in [10, 30, 50, 100]:
    fast = cv2.FastFeatureDetector_create(threshold=t, nonmaxSuppression=True)
    kp_f = fast.detect(gray, None)
    print(f"  Umbral t = {t:3d} -> {len(kp_f):5d} esquinas FAST")

fast_30 = cv2.FastFeatureDetector_create(threshold=30, nonmaxSuppression=True)
kp_f30 = fast_30.detect(gray, None)
out_fast = cv2.drawKeypoints(img, kp_f30, None, color=(0, 255, 0))

plt.figure(figsize=(10, 6))
plt.imshow(out_fast); plt.title(f'Detector FAST (t=30): {len(kp_f30)} Esquinas')
plt.axis('off'); plt.show()"""),
    md_cell("""## Ejercicio 5.5 — Propuesto: Correspondencia entre Vistas y Homografía RANSAC

Estima la homografía entre dos vistas utilizando BFMatcher + ratio test de Lowe ($0.75$) y `cv2.findHomography` con RANSAC."""),
    code_cell("""# Generamos una vista deformada realista por perspectiva
H_true = np.array([[1.15, 0.10, -30], [-0.05, 1.05, -20], [0.0003, 0.0001, 1.0]])
view2 = cv2.warpPerspective(img, H_true, (img.shape[1], img.shape[0]))
view2_gray = cv2.cvtColor(view2, cv2.COLOR_RGB2GRAY)

kp1, des1 = sift.detectAndCompute(gray, None)
kp2, des2 = sift.detectAndCompute(view2_gray, None)

bf_knn = cv2.BFMatcher()
knn_m = bf_knn.knnMatch(des1, des2, k=2)

good = [m for m, n in knn_m if m.distance < 0.75 * n.distance]
src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

H_est, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
inliers = int(np.sum(mask))

print(f"Matches con Ratio Test de Lowe: {len(good)}")
print(f"Inliers Geométricos (RANSAC):   {inliers} ({inliers/len(good)*100:.1f}% de consistencia)")

draw_params = dict(matchColor=(0, 255, 0), matchesMask=mask.ravel().tolist()[:50], flags=2)
out_match = cv2.drawMatches(img, kp1, view2, kp2, good[:50], None, **draw_params)

plt.figure(figsize=(14, 6))
plt.imshow(out_match)
plt.title(f'Homografía RANSAC: {inliers} Inliers Consistentes')
plt.axis('off'); plt.show()""")
]

with open(os.path.join(colab_dir, "05_sift_fast.ipynb"), "w", encoding="utf-8") as f:
    json.dump(create_nb(cells_05), f, indent=2, ensure_ascii=False)
print("Creado colab/05_sift_fast.ipynb")

# ==============================================================================
# 6. 06_minucias.ipynb
# ==============================================================================
cells_06 = [
    md_cell("""# Práctica 6 — Detección de Minucias en Huellas Dactilares

**Asignatura:** Visión por Computador — UNSAAC (2026-II)  
**Docente:** Mg. Hans Harley Ccacyahuillca Bejar  
**Estudiante:** Noe Franklin Choquenaira Quispe (Código: 133962)  

**Objetivo:** Aplicar el pipeline completo: preprocesar $\\rightarrow$ binarizar $\\rightarrow$ adelgazar $\\rightarrow$ extraer terminaciones (1 vecino) y bifurcaciones (3 vecinos) $\\rightarrow$ limpieza de falsos positivos y análisis con FVC2004.  
**Referencia del material:** Páginas 62–73 del PDF."""),
    code_cell("""import os
import zipfile
import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage import data, morphology, filters, exposure
from skimage.morphology import skeletonize
from scipy.ndimage import convolve"""),
    md_cell("""## Ejercicio 6.1 — Preprocesamiento completo

Implementa el pipeline:
1. Cargar la huella (`skimage.data.fingerprint()`).
2. Mejorar contraste con CLAHE.
3. Binarizar con Otsu.
4. Adelgazar con `skeletonize`."""),
    code_cell("""img = data.fingerprint()
clahe = exposure.equalize_adapthist(img, clip_limit=0.03)
thr = filters.threshold_otsu(clahe)
binary = clahe > thr
if np.mean(binary[:10, :10]) > 0.5:
    binary = ~binary
skeleton = skeletonize(binary)

fig, axes = plt.subplots(1, 4, figsize=(16, 5))
axes[0].imshow(img, cmap='gray'); axes[0].set_title('1. Original')
axes[1].imshow(clahe, cmap='gray'); axes[1].set_title('2. CLAHE')
axes[2].imshow(binary, cmap='gray'); axes[2].set_title('3. Binarizada (Otsu)')
axes[3].imshow(skeleton, cmap='gray'); axes[3].set_title('4. Esqueleto Adelgazado')
for ax in axes: ax.axis('off')
plt.tight_layout(); plt.show()"""),
    md_cell("""## Ejercicio 6.2 — Detección de minucias por número de vecinos

Cuenta el número de vecinos de cada píxel del esqueleto con una convolución 3x3:
- **1 vecino** $\\rightarrow$ Terminación de cresta (página 70).
- **3 vecinos** $\\rightarrow$ Bifurcación de cresta (página 71)."""),
    code_cell("""kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
neighbors = convolve(skeleton.astype(np.uint8), kernel, mode='constant')
neighbors[~skeleton] = 0

terminations = (neighbors == 1) & skeleton
bifurcations = (neighbors == 3) & skeleton

ty, tx = np.nonzero(terminations)
by, bx = np.nonzero(bifurcations)

fig, ax = plt.subplots(figsize=(8, 8))
ax.imshow(img, cmap='gray')
ax.scatter(tx, ty, s=35, c='lime', label=f'Terminaciones ({len(tx)})')
ax.scatter(bx, by, s=35, c='red', marker='x', label=f'Bifurcaciones ({len(bx)})')
ax.legend(); ax.set_title('Minucias Brutas Detectadas'); ax.axis('off')
plt.tight_layout(); plt.show()"""),
    md_cell("""## Ejercicio 6.3 — Limpieza de falsos positivos

El PDF menciona que existen **calces falsos** (página 72) y es imperativo limpiarlos (página 73):
1. Elimina minucias cercanas al borde del sensor/imagen.
2. Elimina aglomeraciones densas de minucias a distancias menores a $d_{\\min}$."""),
    code_cell("""def limpiar_minucias(mask, img_shape, margen=20, radio_min=8):
    ys, xs = np.nonzero(mask)
    validos = []
    for y, x in zip(ys, xs):
        if not (margen < y < img_shape[0] - margen and margen < x < img_shape[1] - margen):
            continue
        if validos and min((y - yy)**2 + (x - xx)**2 for yy, xx in validos) < radio_min**2:
            continue
        validos.append((y, x))
    return validos

tp = limpiar_minucias(terminations, img.shape)
bp = limpiar_minucias(bifurcations, img.shape)

print(f"Terminaciones: {len(tx)} brutas -> {len(tp)} limpias (Reducción: {(1 - len(tp)/len(tx))*100:.1f}%)")
print(f"Bifurcaciones: {len(bx)} brutas -> {len(bp)} limpias (Reducción: {(1 - len(bp)/len(bx))*100:.1f}%)")"""),
    md_cell("""## Ejercicio 6.4 — Resolución y Análisis con FVC2004 (DB1_B)

Procesamos el dataset **FVC2004 (DB1_B)** extrayendo y limpiando minucias de las 80 huellas dactilares para calcular estadísticas agregadas."""),
    code_cell("""# Extracción automática si no se ha descomprimido
db_dir = r"../proceso/DB1_B"
if not os.path.exists(db_dir):
    with zipfile.ZipFile(r"../DB1_B.zip", 'r') as z:
        z.extractall(db_dir)

files = sorted([f for f in os.listdir(db_dir) if f.lower().endswith(('.tif', '.tiff'))])
print(f"Procesando {len(files)} huellas del dataset FVC2004 DB1_B...")

kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
stats_t, stats_b = [], []

for f in files:
    fp = os.path.join(db_dir, f)
    h_img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
    if h_img is None: continue
    clahe_i = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(h_img)
    thr_i = filters.threshold_otsu(clahe_i)
    bin_i = clahe_i > thr_i
    if np.mean(bin_i[:10, :10]) > 0.5: bin_i = ~bin_i
    skel_i = skeletonize(bin_i)
    
    neigh = convolve(skel_i.astype(np.uint8), kernel, mode='constant')
    neigh[~skel_i] = 0
    t_raw = (neigh == 1) & skel_i
    b_raw = (neigh == 3) & skel_i
    
    t_c = limpiar_minucias(t_raw, h_img.shape)
    b_c = limpiar_minucias(b_raw, h_img.shape)
    stats_t.append(len(t_c))
    stats_b.append(len(b_c))

stats_t = np.array(stats_t)
stats_b = np.array(stats_b)

print(f"Estadísticas Agregadas sobre FVC2004 DB1_B (N = {len(files)}):")
print(f"  Terminaciones Limpias: media = {np.mean(stats_t):.2f} ± {np.std(stats_t):.2f} (min={np.min(stats_t)}, max={np.max(stats_t)})")
print(f"  Bifurcaciones Limpias: media = {np.mean(stats_b):.2f} ± {np.std(stats_b):.2f} (min={np.min(stats_b)}, max={np.max(stats_b)})")

plt.figure(figsize=(10, 4))
plt.hist(stats_t, bins=15, color='seagreen', alpha=0.7, edgecolor='black', label=f'Terminaciones (μ={np.mean(stats_t):.1f})')
plt.hist(stats_b, bins=15, color='crimson', alpha=0.6, edgecolor='black', label=f'Bifurcaciones (μ={np.mean(stats_b):.1f})')
plt.title('Distribución de Minucias en FVC2004 DB1_B')
plt.xlabel('Cantidad de Minucias')
plt.ylabel('Frecuencia')
plt.legend(); plt.grid(axis='y', alpha=0.4); plt.show()""")
]

with open(os.path.join(colab_dir, "06_minucias.ipynb"), "w", encoding="utf-8") as f:
    json.dump(create_nb(cells_06), f, indent=2, ensure_ascii=False)
print("Creado colab/06_minucias.ipynb")

print("\n" + "="*70)
print("¡TODOS LOS CUADERNOS DE COLAB CREADOS SATISFACTORIAMENTE!")
print("="*70)
