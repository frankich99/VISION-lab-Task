import numpy as np
import matplotlib.pyplot as plt
import os

# Configuración de estilo de gráficos
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['figure.autolayout'] = True

OUT_DIR = "img"
os.makedirs(OUT_DIR, exist_ok=True)

print("="*60)
print("GENERACIÓN DE GRÁFICOS Y VALIDACIÓN COMPUTACIONAL - TAREA 01")
print("="*60)

# ==============================================================================
# EJERCICIO 1: HISTOGRAMAS Y FRECUENCIA RELATIVA
# ==============================================================================
I1 = np.array([
    [0, 1, 2, 3],
    [0, 1, 2, 3],
    [0, 1, 2, 3],
    [0, 1, 2, 3]
], dtype=int)

levels1 = np.arange(4)
counts1 = np.array([np.sum(I1 == k) for k in levels1])
p1 = counts1 / I1.size

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.8))
# Matriz
im1 = ax1.imshow(I1, cmap='gray', vmin=0, vmax=3)
ax1.set_title("Matriz Original $I$ ($4 \\times 4$)", fontsize=11, fontweight='bold')
ax1.set_xticks(range(4))
ax1.set_yticks(range(4))
for i in range(4):
    for j in range(4):
        ax1.text(j, i, str(I1[i, j]), ha="center", va="center", color="red" if I1[i, j] < 2 else "black", fontweight='bold', fontsize=12)
plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="Nivel de Gris $r_k$")

# Histograma
bars = ax2.bar(levels1, counts1, color='#2b5c8f', edgecolor='black', width=0.5, alpha=0.85, label='$h(r_k) = n_k$')
ax2.set_title("Histograma $h(r_k)$ y Frecuencia Relativa $p(r_k)$", fontsize=11, fontweight='bold')
ax2.set_xlabel("Nivel de Intensidad ($r_k$)", fontweight='bold')
ax2.set_ylabel("Frecuencia Absoluta ($n_k$)", fontweight='bold')
ax2.set_xticks(levels1)
ax2.set_ylim(0, 6)
for bar, p in zip(bars, p1):
    y = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, y + 0.15, f"$n_k={int(y)}$\n$p={p:.2f}$", ha='center', va='bottom', fontsize=9.5, fontweight='bold')
ax2.grid(True, linestyle='--', alpha=0.5)

plt.savefig(os.path.join(OUT_DIR, "ejercicio1_resultado.png"), dpi=200)
plt.close()
print("Ejercicio 1 completado.")

# ==============================================================================
# EJERCICIO 2: ECUALIZACIÓN DE HISTOGRAMAS
# ==============================================================================
I2 = np.array([
    [0, 0, 1, 1, 2],
    [0, 1, 1, 2, 2],
    [1, 1, 2, 2, 3],
    [1, 2, 2, 3, 3],
    [2, 2, 3, 3, 4]
], dtype=int)

L2 = 8
counts2 = np.array([np.sum(I2 == k) for k in range(L2)])
p2 = counts2 / I2.size
cdf2 = np.cumsum(p2)
sk_float2 = (L2 - 1) * cdf2
sk2 = np.round(sk_float2).astype(int)

I2_eq = np.zeros_like(I2)
for r in range(5):
    for c in range(5):
        I2_eq[r, c] = sk2[I2[r, c]]

counts2_eq = np.array([np.sum(I2_eq == k) for k in range(L2)])
p2_eq = counts2_eq / I2_eq.size

fig, axs = plt.subplots(2, 2, figsize=(10, 8))

# Matriz Original
im_o = axs[0, 0].imshow(I2, cmap='gray', vmin=0, vmax=7)
axs[0, 0].set_title("Imagen Original $I$ ($5 \\times 5$, $L=8$)", fontweight='bold')
axs[0, 0].set_xticks(range(5))
axs[0, 0].set_yticks(range(5))
for i in range(5):
    for j in range(5):
        axs[0, 0].text(j, i, str(I2[i, j]), ha="center", va="center", color="orange" if I2[i, j] < 3 else "black", fontweight='bold')
plt.colorbar(im_o, ax=axs[0, 0], fraction=0.046, pad=0.04)

# Matriz Ecualizada
im_e = axs[0, 1].imshow(I2_eq, cmap='gray', vmin=0, vmax=7)
axs[0, 1].set_title("Imagen Ecualizada $I_{eq}$ ($5 \\times 5$, $L=8$)", fontweight='bold')
axs[0, 1].set_xticks(range(5))
axs[0, 1].set_yticks(range(5))
for i in range(5):
    for j in range(5):
        axs[0, 1].text(j, i, str(I2_eq[i, j]), ha="center", va="center", color="orange" if I2_eq[i, j] < 4 else "black", fontweight='bold')
plt.colorbar(im_e, ax=axs[0, 1], fraction=0.046, pad=0.04)

# Histograma Original y CDF
ax_h = axs[1, 0]
ax_cdf = ax_h.twinx()
b1 = ax_h.bar(range(L2), counts2, color='#1f77b4', alpha=0.7, edgecolor='black', width=0.45, label='Histograma $h(r_k)$')
l1 = ax_cdf.plot(range(L2), cdf2, color='#d62728', marker='o', linewidth=2, label='CDF Acumulada')
ax_h.set_title("Histograma Original y CDF", fontweight='bold')
ax_h.set_xlabel("Nivel de Gris $r_k$", fontweight='bold')
ax_h.set_ylabel("Frecuencia $n_k$", color='#1f77b4', fontweight='bold')
ax_cdf.set_ylabel("Probabilidad Acumulada CDF", color='#d62728', fontweight='bold')
ax_h.set_xticks(range(L2))
ax_cdf.set_ylim(0, 1.05)
ax_h.set_ylim(0, 11)

# Histograma Ecualizado
axs[1, 1].bar(range(L2), counts2_eq, color='#2ca02c', alpha=0.75, edgecolor='black', width=0.45)
axs[1, 1].set_title("Histograma Ecualizado $h(s_k)$", fontweight='bold')
axs[1, 1].set_xlabel("Nivel de Gris $s_k$", fontweight='bold')
axs[1, 1].set_ylabel("Frecuencia $n_k$", fontweight='bold')
axs[1, 1].set_xticks(range(L2))
axs[1, 1].set_ylim(0, 11)
for i in range(L2):
    if counts2_eq[i] > 0:
        axs[1, 1].text(i, counts2_eq[i] + 0.2, str(counts2_eq[i]), ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "ejercicio2_ecualizacion.png"), dpi=200)
plt.close()
print("Ejercicio 2 completado.")

# ==============================================================================
# EJERCICIO 3: FILTROS PASA BAJO
# ==============================================================================
I3 = np.array([
    [0, 0, 0, 0, 0],
    [0, 9, 9, 9, 0],
    [0, 9, 9, 9, 0],
    [0, 9, 9, 9, 0],
    [0, 0, 0, 0, 0]
], dtype=float)

w_box = np.ones((3, 3)) / 9.0
w_gauss = np.array([
    [1, 2, 1],
    [2, 4, 2],
    [1, 2, 1]
], dtype=float) / 16.0

def convolve2d_same(img, kernel):
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode='constant', constant_values=0)
    out = np.zeros_like(img)
    for r in range(img.shape[0]):
        for c in range(img.shape[1]):
            patch = padded[r:r+kh, c:c+kw]
            out[r, c] = np.sum(patch * kernel)
    return out

I3_box = convolve2d_same(I3, w_box)
I3_gauss = convolve2d_same(I3, w_gauss)

fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
cmap = 'viridis'

im0 = axs[0].imshow(I3, cmap=cmap, vmin=0, vmax=9)
axs[0].set_title("(a) Original $I$\n(Cuadrado $3\\times 3$ central)", fontweight='bold')
for i in range(5):
    for j in range(5):
        axs[0].text(j, i, f"{int(I3[i,j])}", ha='center', va='center', color='white' if I3[i,j] < 5 else 'black', fontweight='bold')

im1 = axs[1].imshow(I3_box, cmap=cmap, vmin=0, vmax=9)
axs[1].set_title(f"(b) Filtro Promedio $3\\times 3$\n$(1,1)={I3_box[1,1]:.1f}, (2,2)={I3_box[2,2]:.1f}$", fontweight='bold')
for i in range(5):
    for j in range(5):
        axs[1].text(j, i, f"{I3_box[i,j]:.1f}", ha='center', va='center', color='white' if I3_box[i,j] < 4.5 else 'black', fontsize=8.5, fontweight='bold')

im2 = axs[2].imshow(I3_gauss, cmap=cmap, vmin=0, vmax=9)
axs[2].set_title(f"(c) Filtro Gaussiano $3\\times 3$\n$(1,1)={I3_gauss[1,1]:.2f}, (2,2)={I3_gauss[2,2]:.1f}$", fontweight='bold')
for i in range(5):
    for j in range(5):
        axs[2].text(j, i, f"{I3_gauss[i,j]:.1f}", ha='center', va='center', color='white' if I3_gauss[i,j] < 4.5 else 'black', fontsize=8.5, fontweight='bold')

for ax in axs:
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "ejercicio3_pasabajo.png"), dpi=200)
plt.close()
print("Ejercicio 3 completado.")

# ==============================================================================
# EJERCICIO 4: FILTRO PASA ALTO (LAPLACIANO VS SOBEL GY)
# ==============================================================================
I4 = np.array([
    [5, 5, 5, 5],
    [5, 5, 5, 5],
    [100, 100, 100, 100],
    [100, 100, 100, 100]
], dtype=float)

w_lap = np.array([
    [0, -1, 0],
    [-1, 4, -1],
    [0, -1, 0]
], dtype=float)

w_sobel_y = np.array([
    [-1, -2, -1],
    [0, 0, 0],
    [1, 2, 1]
], dtype=float)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))

# Diagrama de corte transversal vertical
rows = np.array([0, 1, 2, 3])
profile = I4[:, 1]
ax1.plot(rows, profile, marker='s', color='black', linewidth=2.5, markersize=8, label='Intensidad Original')
ax1.axvline(x=1.5, color='red', linestyle='--', linewidth=1.5, label='Borde Horizontal ($y=1.5$)')
ax1.set_title("Perfil Vertical de Intensidad (Paso Escalón)", fontweight='bold')
ax1.set_xlabel("Fila ($x$)", fontweight='bold')
ax1.set_ylabel("Nivel de Gris", fontweight='bold')
ax1.set_xticks(rows)
ax1.set_ylim(-10, 120)
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend(loc='upper left')

# Comparación numérica de respuestas
filt_names = ['Laplaciano 4-vecinos\nen (2,1) y (2,2)', 'Sobel $G_y$\nen (2,1) y (2,2)']
responses = [95, 380]
colors = ['#d95f02', '#7570b3']

bars = ax2.bar(filt_names, responses, color=colors, edgecolor='black', width=0.45, alpha=0.85)
ax2.set_title("Comparación de Magnitud de Detección de Borde", fontweight='bold')
ax2.set_ylabel("Magnitud de Respuesta del Filtro", fontweight='bold')
ax2.set_ylim(0, 440)
for bar in bars:
    y = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, y + 8, f"{int(y)}", ha='center', va='bottom', fontsize=12, fontweight='bold')
ax2.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "ejercicio4_pasaalto.png"), dpi=200)
plt.close()
print("Ejercicio 4 completado.")

# ==============================================================================
# EJERCICIO 5: FILTRO PASA BANDA
# ==============================================================================
I5 = np.array([
    [0, 0, 0, 0, 0],
    [0, 100, 100, 100, 0],
    [0, 100, 0, 100, 0],
    [0, 100, 100, 100, 0],
    [0, 0, 0, 0, 0]
], dtype=float)

w_bp = np.array([
    [-1, -1, -1, -1, -1],
    [-1,  1,  1,  1, -1],
    [-1,  1,  8,  1, -1],
    [-1,  1,  1,  1, -1],
    [-1, -1, -1, -1, -1]
], dtype=float) / 25.0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))

# Matriz imagen I5
im1 = ax1.imshow(I5, cmap='copper', vmin=0, vmax=100)
ax1.set_title("Imagen $I$ con Estructura Anular 3x3\n(Hueco en el centro $(2,2)$)", fontweight='bold')
ax1.set_xticks(range(5))
ax1.set_yticks(range(5))
for i in range(5):
    for j in range(5):
        ax1.text(j, i, f"{int(I5[i,j])}", ha='center', va='center', color='cyan' if I5[i,j] == 0 else 'white', fontweight='bold', fontsize=9.5)
plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

# Comparación en el centro
models = ['Pasa Banda\nKernel 5x5', 'Pasa Bajo\nPromedio 5x5', 'Diferencia\n$PB_{3\\times 3} - PB_{5\\times 5}$']
vals_center = [32.0, 32.0, 56.89]
b_c = ax2.bar(models, vals_center, color=['#e7298a', '#1b9e77', '#d95f02'], edgecolor='black', width=0.45, alpha=0.85)
ax2.set_title("Respuesta en el Centro $(2,2)$ según Filtro", fontweight='bold')
ax2.set_ylabel("Valor de Respuesta", fontweight='bold')
ax2.set_ylim(0, 70)
for bar in b_c:
    y = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, y + 1.2, f"{y:.1f}", ha='center', va='bottom', fontsize=11, fontweight='bold')
ax2.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "ejercicio5_pasabanda.png"), dpi=200)
plt.close()
print("Ejercicio 5 completado.")

# ==============================================================================
# EJERCICIO 6: EJERCICIO INTEGRADOR 3 (ANÁLISIS COMPARATIVO)
# ==============================================================================
I6 = np.array([
    [0, 0, 0, 255, 255],
    [0, 0, 0, 255, 255],
    [0, 0, 0, 255, 255],
    [0, 0, 0, 255, 255],
    [0, 0, 0, 255, 255]
], dtype=float)

# Ecualizada
I6_eq = np.where(I6 == 0, 153.0, 255.0)

# Pasa Bajo (Promedio 3x3)
I6_pb = convolve2d_same(I6, w_box)

# Pasa Alto (Sobel Gx)
w_sobel_x = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=float)
I6_sobel_x = convolve2d_same(I6, w_sobel_x)

# Laplaciano
I6_lap = convolve2d_same(I6, w_lap)

# Pasa Banda
I6_bp = convolve2d_same(I6, w_bp)

fig, axs = plt.subplots(2, 3, figsize=(13, 8))

titles = [
    "(a) Original $I$ (Borde Vertical)",
    "(b) Ecualizada $I_{eq}$ ($s_0=153$)",
    "(c) Pasa Bajo (Difuminado)",
    "(d1) Sobel $G_x$ (Borde Positivo)",
    "(d2) Laplaciano (Cruce por Cero)",
    "(e) Pasa Banda (Banda de Transición)"
]

imgs = [I6, I6_eq, I6_pb, I6_sobel_x, I6_lap, I6_bp]
cmaps = ['gray', 'gray', 'gray', 'coolwarm', 'coolwarm', 'viridis']

for ax, im_data, t, cm in zip(axs.flat, imgs, titles, cmaps):
    im = ax.imshow(im_data, cmap=cm)
    ax.set_title(t, fontweight='bold', fontsize=10.5)
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "ejercicio6_integrador.png"), dpi=200)
plt.close()

# Perfil horizontal de intensidades para Ejercicio Integrador
fig, ax = plt.subplots(figsize=(8.5, 4.2))
cols = np.arange(5)
ax.plot(cols, I6[2, :], marker='o', linewidth=2.5, color='black', label='Original (Fila 2)')
ax.plot(cols, I6_eq[2, :], marker='s', linewidth=2, color='#1f77b4', linestyle='--', label='Ecualizada (Fila 2)')
ax.plot(cols, I6_pb[2, :], marker='^', linewidth=2, color='#2ca02c', label='Pasa Bajo (Difuminado)')
ax.plot(cols, I6_sobel_x[2, :]/4.0, marker='d', linewidth=2, color='#d62728', label='Sobel $G_x / 4$ (Detector)')

ax.set_title("Comparación de Perfiles Horizontales (Fila Central $x=2$)", fontweight='bold', fontsize=11)
ax.set_xlabel("Columna ($y$)", fontweight='bold')
ax.set_ylabel("Nivel / Respuesta Normalizada", fontweight='bold')
ax.set_xticks(cols)
ax.grid(True, linestyle='--', alpha=0.6)
ax.legend(loc='upper left', frameon=True)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "ejercicio6_perfiles.png"), dpi=200)
plt.close()
print("Ejercicio 6 completado.")
print("TODAS LAS FIGURAS SE HAN GENERADO SATISFACTORIAMENTE.")
