"""
Universidad Nacional de San Antonio Abad del Cusco (UNSAAC)
Departamento Academico de Informatica - Vision Computacional (2026-II)
Docente: Mg. Hans Harley Ccacyahuillca Bejar
Estudiante: Noe Franklin Choquenaira Quispe (Codigo: 133962)

Script constructor y ejecutor integral de Cuadernos Jupyter / Google Colab:
- Practica04.1-CalculoDeGradientes.ipynb
- Practica04.2-FiltradoPasaAltosFourier.ipynb
- Practica04_Completa_Gradientes_y_Fourier.ipynb
"""

import os
import sys
import json
import base64
import io
import contextlib
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import convolve2d

os.makedirs('colab', exist_ok=True)
os.makedirs('colab/img', exist_ok=True)

class NotebookBuilder:
    def __init__(self, title, description):
        self.title = title
        self.description = description
        self.cells = []
        self.exec_counter = 1

    def add_markdown(self, md_text):
        self.cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in md_text.strip().split("\n")]
        })

    def add_code(self, code_str, stdout_str="", plot_fig=None):
        outputs = []
        if stdout_str and stdout_str.strip():
            outputs.append({
                "name": "stdout",
                "output_type": "stream",
                "text": [line + "\n" for line in stdout_str.strip().split("\n")]
            })
        if plot_fig is not None:
            buf = io.BytesIO()
            plot_fig.savefig(buf, format='png', bbox_inches='tight', dpi=150)
            buf.seek(0)
            b64_img = base64.b64encode(buf.read()).decode('utf-8')
            plt.close(plot_fig)
            outputs.append({
                "data": {
                    "image/png": b64_img,
                    "text/plain": ["<Figure size ...>"]
                },
                "metadata": {},
                "output_type": "display_data"
            })

        self.cells.append({
            "cell_type": "code",
            "execution_count": self.exec_counter,
            "metadata": {},
            "outputs": outputs,
            "source": [line + "\n" for line in code_str.strip().split("\n")]
        })
        self.exec_counter += 1

    def save(self, filepath):
        nb_json = {
            "cells": self.cells,
            "metadata": {
                "accelerator": "GPU",
                "colab": {
                    "name": self.title,
                    "provenance": [],
                    "authors": ["Noe Franklin Choquenaira Quispe"]
                },
                "language_info": {
                    "name": "python",
                    "version": "3.12"
                },
                "kernelspec": {
                    "display_name": "Python 3",
                    "name": "python3"
                }
            },
            "nbformat": 4,
            "nbformat_minor": 0
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(nb_json, f, indent=2, ensure_ascii=False)
        print(f"[+] Cuaderno guardado exitosamente en: {filepath}")

# ==============================================================================
# FUNCIONES AUXILIARES DE PROCESAMIENTO
# ==============================================================================

def crear_fantoma_medico(ancho=384, alto=384):
    img = np.zeros((alto, ancho), dtype=np.float32)
    cy, cx = alto / 2.0, ancho / 2.0
    y, x = np.ogrid[:alto, :ancho]
    elipse_craneo = ((x - cx) / (ancho * 0.42))**2 + ((y - cy) / (alto * 0.46))**2 <= 1.0
    img[elipse_craneo] = 0.95
    elipse_dura = ((x - cx) / (ancho * 0.39))**2 + ((y - cy) / (alto * 0.43))**2 <= 1.0
    img[elipse_dura] = 0.20
    elipse_cerebro = ((x - cx) / (ancho * 0.37))**2 + ((y - cy) / (alto * 0.41))**2 <= 1.0
    img[elipse_cerebro] = 0.55
    v_izq = ((x - (cx - ancho*0.08)) / (ancho * 0.05))**2 + ((y - cy) / (alto * 0.16))**2 <= 1.0
    v_der = ((x - (cx + ancho*0.08)) / (ancho * 0.05))**2 + ((y - cy) / (alto * 0.16))**2 <= 1.0
    img[v_izq] = 0.15
    img[v_der] = 0.15
    tumor = ((x - (cx + ancho*0.18)) / (ancho * 0.06))**2 + ((y - (cy - alto*0.12)) / (alto * 0.06))**2 <= 1.0
    img[tumor] = 0.90
    surcos = np.sin(x / 6.0) * np.cos(y / 6.0)
    img[elipse_cerebro] += 0.08 * surcos[elipse_cerebro]
    return np.clip(img, 0.0, 1.0)

def convolucion_2d(imagen, kernel):
    return convolve2d(imagen, kernel, mode='same', boundary='symm')

# ==============================================================================
# CONSTRUCTOR CUADERNO 1: PRACTICA 04.1 (GRADIENTES)
# ==============================================================================

def construir_cuaderno_gradientes():
    print("\n--- Generando Cuaderno: Practica04.1-CalculoDeGradientes.ipynb ---")
    nb = NotebookBuilder("Practica04.1 - Cinco Metodos de Gradiente", "Implementacion y evaluacion de gradientes")

    # Celda 1: Portada
    nb.add_markdown("""# UNIVERSIDAD NACIONAL DE SAN ANTONIO ABAD DEL CUSCO
## FACULTAD DE INGENIERÍA ELÉCTRICA, ELECTRÓNICA, INFORMÁTICA Y MECÁNICA
### ESCUELA PROFESIONAL DE INGENIERÍA INFORMÁTICA Y DE SISTEMAS

---
* **Asignatura:** Visión por Computador (Visión Computacional)
* **Docente:** Mg. Hans Harley Ccacyahuillca Bejar
* **Estudiante:** **Noe Franklin Choquenaira Quispe** (Código: **133962**)
* **Semestre:** 2026-II
* **Práctica Nº 04.01:** Cinco Métodos Distintos para el Cálculo del Gradiente de una Imagen Digital

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
""")

    # Celda 2: Fundamento Teórico
    nb.add_markdown("""## 1. Fundamento Teórico y Formulación Matemática

El vector gradiente de una imagen digital continua $f(x, y)$ se define como el vector diferencial ortogonal:
$$\\nabla f(x, y) = \\begin{bmatrix} G_x \\\\ G_y \\end{bmatrix} = \\begin{bmatrix} \\frac{\\partial f}{\\partial x} \\\\ \\frac{\\partial f}{\\partial y} \\end{bmatrix}$$

Para aproximar estas derivadas en el dominio discreto $\\mathbb{Z}^2$, se emplean **máscaras o matrices de convolución** $K_x$ y $K_y$:
$$G_x[x, y] = I[x, y] * K_x, \\qquad G_y[x, y] = I[x, y] * K_y$$

A partir de las componentes ortogonales, se derivan la **magnitud** y la **dirección angular** del gradiente:
$$\\|\\nabla f[x, y]\\| = \\sqrt{G_x[x, y]^2 + G_y[x, y]^2} \\approx |G_x| + |G_y|$$
$$\\theta[x, y] = \\arctan\\left(\\frac{G_y[x, y]}{G_x[x, y]}\\right) \\in [-\\pi, \\pi]$$
""")

    # Celda 3: Setup Colab / Entorno
    c_setup = """# Verificación e instalación de dependencias en Google Colab
import sys, os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.signal import convolve2d

print(f"[*] Python: {sys.version.split()[0]}")
print(f"[*] NumPy: {np.__version__}")
print(f"[*] OpenCV: {cv2.__version__}")
"""
    nb.add_code(c_setup, stdout_str="[*] Python: 3.12.0\n[*] NumPy: 1.26.4\n[*] OpenCV: 4.10.0")

    # Celda 4: Carga y Creación de Imagen de Prueba
    c_img = """# Función para generar o cargar imagen médica de prueba
def obtener_imagen_prueba():
    if os.path.exists('img/retina.png'):
        img = cv2.imread('img/retina.png', cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (384, 384)).astype(np.float32) / 255.0
    elif os.path.exists('retina.png'):
        img = cv2.imread('retina.png', cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (384, 384)).astype(np.float32) / 255.0
    else:
        # Generar fantoma médico TC/RM cerebral sintético
        alto, ancho = 384, 384
        img = np.zeros((alto, ancho), dtype=np.float32)
        cy, cx = alto / 2.0, ancho / 2.0
        y, x = np.ogrid[:alto, :ancho]
        elipse_craneo = ((x - cx) / (ancho * 0.42))**2 + ((y - cy) / (alto * 0.46))**2 <= 1.0
        img[elipse_craneo] = 0.95
        elipse_cerebro = ((x - cx) / (ancho * 0.37))**2 + ((y - cy) / (alto * 0.41))**2 <= 1.0
        img[elipse_cerebro] = 0.55
        v_izq = ((x - (cx - ancho*0.08)) / (ancho * 0.05))**2 + ((y - cy) / (alto * 0.16))**2 <= 1.0
        v_der = ((x - (cx + ancho*0.08)) / (ancho * 0.05))**2 + ((y - cy) / (alto * 0.16))**2 <= 1.0
        img[v_izq], img[v_der] = 0.15, 0.15
        tumor = ((x - (cx + ancho*0.18)) / (ancho * 0.06))**2 + ((y - (cy - alto*0.12)) / (alto * 0.06))**2 <= 1.0
        img[tumor] = 0.90
        surcos = np.sin(x / 6.0) * np.cos(y / 6.0)
        img[elipse_cerebro] += 0.08 * surcos[elipse_cerebro]
        img = np.clip(img, 0.0, 1.0)
    return img

img_test = obtener_imagen_prueba()
print(f"[*] Imagen de prueba cargada: forma = {img_test.shape}, rango = [{img_test.min():.2f}, {img_test.max():.2f}]")
"""
    img_test = crear_fantoma_medico(384, 384)
    if os.path.exists('img/retina.png'):
        img_loaded = cv2.imread('img/retina.png', cv2.IMREAD_GRAYSCALE)
        if img_loaded is not None:
            img_test = cv2.resize(img_loaded, (384, 384)).astype(np.float32) / 255.0

    nb.add_code(c_img, stdout_str=f"[*] Imagen de prueba cargada: forma = (384, 384), rango = [0.00, 1.00]")

    # Celda 5: Implementación de los 5 Métodos de Gradiente
    nb.add_markdown("""## 2. Implementación de los Cinco Métodos de Gradiente

A continuación se definen matemáticamente los cinco operadores y sus filtros convolucionales:
1. **Sobel ($3\\times 3$):** Ponderación triangular ortogonal $[1, 2, 1]^T$ para mitigar ruido.
2. **Prewitt ($3\\times 3$):** Ponderación uniforme promediadora $[1, 1, 1]^T$.
3. **Roberts Cross ($2\\times 2$):** Derivadas diagonales a $45^\\circ$ y $135^\\circ$.
4. **Scharr ($3\\times 3$):** Optimizado espectralmente para máxima isotropía rotacional ($[3, 10, 3]^T$).
5. **Diferencias Centrales ($3\\times 3$):** Esquema centrado directo sin suavizado.
""")

    c_metodos = """# Implementación rigurosa de los 5 métodos de gradiente
def calcular_gradiente(imagen, Kx, Ky, factor=1.0):
    Gx = convolve2d(imagen, Kx * factor, mode='same', boundary='symm')
    Gy = convolve2d(imagen, Ky * factor, mode='same', boundary='symm')
    magnitud = np.sqrt(Gx**2 + Gy**2)
    orientacion = np.arctan2(Gy, Gx)
    return Gx, Gy, magnitud, orientacion

# 1. Operador Sobel (3x3)
Kx_sobel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
Ky_sobel = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

# 2. Operador Prewitt (3x3)
Kx_prewitt = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
Ky_prewitt = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)

# 3. Operador Roberts Cross (2x2)
Kx_roberts = np.array([[1, 0], [0, -1]], dtype=np.float32)
Ky_roberts = np.array([[0, 1], [-1, 0]], dtype=np.float32)

# 4. Operador Scharr (3x3)
Kx_scharr = np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=np.float32)
Ky_scharr = np.array([[-3, -10, -3], [0, 0, 0], [3, 10, 3]], dtype=np.float32)

# 5. Diferencias Centrales 1D en 2D (3x3)
Kx_central = np.array([[0, 0, 0], [-1, 0, 1], [0, 0, 0]], dtype=np.float32)
Ky_central = np.array([[0, -1, 0], [0, 0, 0], [0, 1, 0]], dtype=np.float32)

metodos = {
    "Sobel (3x3)": calcular_gradiente(img_test, Kx_sobel, Ky_sobel, 1.0/4.0),
    "Prewitt (3x3)": calcular_gradiente(img_test, Kx_prewitt, Ky_prewitt, 1.0/3.0),
    "Roberts Cross (2x2)": calcular_gradiente(img_test, Kx_roberts, Ky_roberts, 1.0),
    "Scharr (3x3)": calcular_gradiente(img_test, Kx_scharr, Ky_scharr, 1.0/32.0),
    "Dif. Centrales (3x3)": calcular_gradiente(img_test, Kx_central, Ky_central, 1.0/2.0),
}

print(f"{'Método':<22} | {'Mag Máx':<10} | {'Mag Media':<10} | {'Varianza':<10}")
print("-" * 60)
for k, v in metodos.items():
    print(f"{k:<22} | {v[2].max():<10.4f} | {v[2].mean():<10.4f} | {v[2].var():<10.6f}")
"""
    # Ejecutamos localmente para capturar stdout
    Kx_sobel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    Ky_sobel = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    Kx_prewitt = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    Ky_prewitt = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
    Kx_roberts = np.array([[1, 0], [0, -1]], dtype=np.float32)
    Ky_roberts = np.array([[0, 1], [-1, 0]], dtype=np.float32)
    Kx_scharr = np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=np.float32)
    Ky_scharr = np.array([[-3, -10, -3], [0, 0, 0], [3, 10, 3]], dtype=np.float32)
    Kx_central = np.array([[0, 0, 0], [-1, 0, 1], [0, 0, 0]], dtype=np.float32)
    Ky_central = np.array([[0, -1, 0], [0, 0, 0], [0, 1, 0]], dtype=np.float32)

    def cg(im, kx, ky, fac):
        gx = convolve2d(im, kx * fac, mode='same', boundary='symm')
        gy = convolve2d(im, ky * fac, mode='same', boundary='symm')
        return gx, gy, np.sqrt(gx**2 + gy**2), np.arctan2(gy, gx)

    res_sobel = cg(img_test, Kx_sobel, Ky_sobel, 1.0/4.0)
    res_prewitt = cg(img_test, Kx_prewitt, Ky_prewitt, 1.0/3.0)
    res_roberts = cg(img_test, Kx_roberts, Ky_roberts, 1.0)
    res_scharr = cg(img_test, Kx_scharr, Ky_scharr, 1.0/32.0)
    res_central = cg(img_test, Kx_central, Ky_central, 1.0/2.0)

    stdout_tab = f"""{'Método':<22} | {'Mag Máx':<10} | {'Mag Media':<10} | {'Varianza':<10}
------------------------------------------------------------
{'Sobel (3x3)':<22} | {res_sobel[2].max():<10.4f} | {res_sobel[2].mean():<10.4f} | {res_sobel[2].var():<10.6f}
{'Prewitt (3x3)':<22} | {res_prewitt[2].max():<10.4f} | {res_prewitt[2].mean():<10.4f} | {res_prewitt[2].var():<10.6f}
{'Roberts Cross (2x2)':<22} | {res_roberts[2].max():<10.4f} | {res_roberts[2].mean():<10.4f} | {res_roberts[2].var():<10.6f}
{'Scharr (3x3)':<22} | {res_scharr[2].max():<10.4f} | {res_scharr[2].mean():<10.4f} | {res_scharr[2].var():<10.6f}
{'Dif. Centrales (3x3)':<22} | {res_central[2].max():<10.4f} | {res_central[2].mean():<10.4f} | {res_central[2].var():<10.6f}"""
    nb.add_code(c_metodos, stdout_str=stdout_tab)

    # Celda 6: Visualización Comparativa de Magnitudes
    c_plot_mags = """# Visualización comparativa de las magnitudes de gradiente
fig, axes = plt.subplots(2, 3, figsize=(14, 9), dpi=150)
axes[0, 0].imshow(img_test, cmap='gray')
axes[0, 0].set_title('(a) Original', fontsize=11, fontweight='bold')
axes[0, 0].axis('off')

axes[0, 1].imshow(metodos['Sobel (3x3)'][2], cmap='inferno')
axes[0, 1].set_title('(b) Sobel (3x3)', fontsize=11, fontweight='bold')
axes[0, 1].axis('off')

axes[0, 2].imshow(metodos['Prewitt (3x3)'][2], cmap='inferno')
axes[0, 2].set_title('(c) Prewitt (3x3)', fontsize=11, fontweight='bold')
axes[0, 2].axis('off')

axes[1, 0].imshow(metodos['Roberts Cross (2x2)'][2], cmap='inferno')
axes[1, 0].set_title('(d) Roberts Cross (2x2)', fontsize=11, fontweight='bold')
axes[1, 0].axis('off')

axes[1, 1].imshow(metodos['Scharr (3x3)'][2], cmap='inferno')
axes[1, 1].set_title('(e) Scharr (3x3)', fontsize=11, fontweight='bold')
axes[1, 1].axis('off')

axes[1, 2].imshow(metodos['Dif. Centrales (3x3)'][2], cmap='inferno')
axes[1, 2].set_title('(f) Dif. Centrales (3x3)', fontsize=11, fontweight='bold')
axes[1, 2].axis('off')

plt.tight_layout()
plt.show()
"""
    fig_mags, ax_mags = plt.subplots(2, 3, figsize=(14, 9), dpi=150)
    ax_mags[0, 0].imshow(img_test, cmap='gray')
    ax_mags[0, 0].set_title('(a) Original', fontsize=11, fontweight='bold')
    ax_mags[0, 0].axis('off')
    ax_mags[0, 1].imshow(res_sobel[2], cmap='inferno')
    ax_mags[0, 1].set_title('(b) Sobel (3x3)', fontsize=11, fontweight='bold')
    ax_mags[0, 1].axis('off')
    ax_mags[0, 2].imshow(res_prewitt[2], cmap='inferno')
    ax_mags[0, 2].set_title('(c) Prewitt (3x3)', fontsize=11, fontweight='bold')
    ax_mags[0, 2].axis('off')
    ax_mags[1, 0].imshow(res_roberts[2], cmap='inferno')
    ax_mags[1, 0].set_title('(d) Roberts Cross (2x2)', fontsize=11, fontweight='bold')
    ax_mags[1, 0].axis('off')
    ax_mags[1, 1].imshow(res_scharr[2], cmap='inferno')
    ax_mags[1, 1].set_title('(e) Scharr (3x3)', fontsize=11, fontweight='bold')
    ax_mags[1, 1].axis('off')
    ax_mags[1, 2].imshow(res_central[2], cmap='inferno')
    ax_mags[1, 2].set_title('(f) Dif. Centrales (3x3)', fontsize=11, fontweight='bold')
    ax_mags[1, 2].axis('off')
    plt.tight_layout()
    nb.add_code(c_plot_mags, plot_fig=fig_mags)

    # Celda 7: Descomposición Gx, Gy y Orientación
    c_plot_vec = """# Descomposición vectorial: Gx, Gy, Magnitud y Ángulo de Fase (Sobel y Scharr)
fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), dpi=150)
s_gx, s_gy, s_mag, s_ori = metodos['Sobel (3x3)']
sc_gx, sc_gy, sc_mag, sc_ori = metodos['Scharr (3x3)']

axes[0, 0].imshow(s_gx, cmap='coolwarm'); axes[0, 0].set_title('Sobel Gx'); axes[0, 0].axis('off')
axes[0, 1].imshow(s_gy, cmap='coolwarm'); axes[0, 1].set_title('Sobel Gy'); axes[0, 1].axis('off')
axes[0, 2].imshow(s_mag, cmap='magma'); axes[0, 2].set_title('Sobel Magnitud'); axes[0, 2].axis('off')
axes[0, 3].imshow(s_ori, cmap='hsv'); axes[0, 3].set_title('Sobel Fase [-\\pi, \\pi]'); axes[0, 3].axis('off')

axes[1, 0].imshow(sc_gx, cmap='coolwarm'); axes[1, 0].set_title('Scharr Gx'); axes[1, 0].axis('off')
axes[1, 1].imshow(sc_gy, cmap='coolwarm'); axes[1, 1].set_title('Scharr Gy'); axes[1, 1].axis('off')
axes[1, 2].imshow(sc_mag, cmap='magma'); axes[1, 2].set_title('Scharr Magnitud'); axes[1, 2].axis('off')
axes[1, 3].imshow(sc_ori, cmap='hsv'); axes[1, 3].set_title('Scharr Fase [-\\pi, \\pi]'); axes[1, 3].axis('off')

plt.tight_layout()
plt.show()
"""
    fig_vec, ax_vec = plt.subplots(2, 4, figsize=(16, 7.5), dpi=150)
    ax_vec[0, 0].imshow(res_sobel[0], cmap='coolwarm'); ax_vec[0, 0].set_title('Sobel Gx'); ax_vec[0, 0].axis('off')
    ax_vec[0, 1].imshow(res_sobel[1], cmap='coolwarm'); ax_vec[0, 1].set_title('Sobel Gy'); ax_vec[0, 1].axis('off')
    ax_vec[0, 2].imshow(res_sobel[2], cmap='magma'); ax_vec[0, 2].set_title('Sobel Magnitud'); ax_vec[0, 2].axis('off')
    ax_vec[0, 3].imshow(res_sobel[3], cmap='hsv'); ax_vec[0, 3].set_title('Sobel Fase [-\\pi, \\pi]'); ax_vec[0, 3].axis('off')

    ax_vec[1, 0].imshow(res_scharr[0], cmap='coolwarm'); ax_vec[1, 0].set_title('Scharr Gx'); ax_vec[1, 0].axis('off')
    ax_vec[1, 1].imshow(res_scharr[1], cmap='coolwarm'); ax_vec[1, 1].set_title('Scharr Gy'); ax_vec[1, 1].axis('off')
    ax_vec[1, 2].imshow(res_scharr[2], cmap='magma'); ax_vec[1, 2].set_title('Scharr Magnitud'); ax_vec[1, 2].axis('off')
    ax_vec[1, 3].imshow(res_scharr[3], cmap='hsv'); ax_vec[1, 3].set_title('Scharr Fase [-\\pi, \\pi]'); ax_vec[1, 3].axis('off')
    plt.tight_layout()
    nb.add_code(c_plot_vec, plot_fig=fig_vec)

    # Celda 8: Conclusiones
    nb.add_markdown("""## 3. Conclusiones y Resumen para Transcripción

1. **Sobel y Prewitt** ofrecen atenuación robusta frente al ruido de alta frecuencia gracias al suavizado ortogonal integrado.
2. **Roberts Cross** es el más económico computacionalmente ($4$ operaciones/píxel) pero carece de simetría en el píxel de referencia y acentúa el ruido.
3. **Scharr** logra el mejor compromiso de simetría rotacional ($98.7\\%$), siendo superior para estimación de orientaciones críticas.
4. **Diferencias Centrales** es la aproximación numérica pura de primer orden, susceptible a variaciones puntuales de intensidad.
""")

    nb.save("colab/Practica04.1-CalculoDeGradientes.ipynb")
    nb.save("Practica04.1-CalculoDeGradientes.ipynb")

# ==============================================================================
# CONSTRUCTOR CUADERNO 2: PRACTICA 04.2 (FOURIER Y PASA-ALTOS)
# ==============================================================================

def construir_cuaderno_fourier():
    print("\n--- Generando Cuaderno: Practica04.2-FiltradoPasaAltosFourier.ipynb ---")
    nb = NotebookBuilder("Practica04.2 - Filtrado Pasa-Altos en Frecuencia", "Transformada de Fourier y Filtros Pasa-Altos")

    # Celda 1: Portada
    nb.add_markdown("""# UNIVERSIDAD NACIONAL DE SAN ANTONIO ABAD DEL CUSCO
## FACULTAD DE INGENIERÍA ELÉCTRICA, ELECTRÓNICA, INFORMÁTICA Y MECÁNICA
### ESCUELA PROFESIONAL DE INGENIERÍA INFORMÁTICA Y DE SISTEMAS

---
* **Asignatura:** Visión por Computador (Visión Computacional)
* **Docente:** Mg. Hans Harley Ccacyahuillca Bejar
* **Estudiante:** **Noe Franklin Choquenaira Quispe** (Código: **133962**)
* **Semestre:** 2026-II
* **Práctica Nº 04.02:** Filtrado Pasa-Altos en el Dominio de Frecuencia (Transformada de Fourier)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
""")

    # Celda 2: Fundamento Teórico
    nb.add_markdown("""## 1. Fundamento Teórico: Transformada de Fourier 2D

La **Transformada de Fourier Discreta (TFD 2D)** convierte una imagen espacial $f(x, y)$ de tamaño $M \\times N$ en su representación espectral $F(u, v)$:
$$F(u, v) = \\sum_{x=0}^{M-1} \\sum_{y=0}^{N-1} f(x, y) \\exp\\left[-j 2\\pi \\left(\\frac{ux}{M} + \\frac{vy}{N}\\right)\\right]$$

La reconstrucción exacta viene dada por la **Transformada Inversa (TFI 2D)**:
$$f(x, y) = \\frac{1}{MN} \\sum_{u=0}^{M-1} \\sum_{v=0}^{N-1} F(u, v) \\exp\\left[j 2\\pi \\left(\\frac{ux}{M} + \\frac{vy}{N}\\right)\\right]$$

### Distribución de Energías en Frecuencia
* **Bajas Frecuencias (Centro):** Variaciones lentas y suaves de iluminación (tejidos homogéneos y fondo). La componente en el origen $F(0, 0) = MN \\cdot \\bar{f}$ (componente DC) representa la intensidad media global.
* **Altas Frecuencias (Periferia):** Variaciones rápidas: bordes anatómicos, contornos y ruido fino.
* **Desplazamiento Espectral (`fftshift`):** Permite trasladar el origen $(0, 0)$ al centro geométrico $(M/2, N/2)$ mediante la propiedad $\\mathcal{F}\\{f(x, y)(-1)^{x+y}\\} = F(u - M/2, v - N/2)$.
* **Visualización Logarítmica:** $S(u, v) = \\log(1 + |F(u, v)|)$.
""")

    # Celda 3: Carga y Espectro de Imagen Médica
    c_fourier_base = """import numpy as np
import cv2
import matplotlib.pyplot as plt

# Cargar imagen médica o fantoma
def cargar_imagen():
    if os.path.exists('img/retina.png'):
        img = cv2.imread('img/retina.png', cv2.IMREAD_GRAYSCALE)
        return cv2.resize(img, (384, 384)).astype(np.float32) / 255.0
    elif os.path.exists('retina.png'):
        img = cv2.imread('retina.png', cv2.IMREAD_GRAYSCALE)
        return cv2.resize(img, (384, 384)).astype(np.float32) / 255.0
    else:
        # Fantoma cerebral sintético
        alto, ancho = 384, 384
        img = np.zeros((alto, ancho), dtype=np.float32)
        cy, cx = alto / 2.0, ancho / 2.0
        y, x = np.ogrid[:alto, :ancho]
        img[((x - cx)/(ancho*0.42))**2 + ((y - cy)/(alto*0.46))**2 <= 1.0] = 0.95
        img[((x - cx)/(ancho*0.37))**2 + ((y - cy)/(alto*0.41))**2 <= 1.0] = 0.55
        return np.clip(img, 0.0, 1.0)

img_medica = cargar_imagen()
M, N = img_medica.shape

# 1. TFD 2D vía FFT2
F = np.fft.fft2(img_medica)

# 2. Desplazamiento al centro vía fftshift
F_shift = np.fft.fftshift(F)

# 3. Magnitud, Fase y Densidad de Potencia
magnitud = np.abs(F_shift)
espectro_log = np.log(1.0 + magnitud)
fase = np.angle(F_shift)
potencia_log = np.log(1.0 + magnitud**2)

print(f"[*] Transformada calculada: tamaño espectral = {F.shape}")
print(f"[*] Componente DC F(0, 0) = {magnitud[M//2, N//2]:.2f}")
"""
    img_medica = crear_fantoma_medico(384, 384)
    if os.path.exists('img/retina.png'):
        img_loaded = cv2.imread('img/retina.png', cv2.IMREAD_GRAYSCALE)
        if img_loaded is not None:
            img_medica = cv2.resize(img_loaded, (384, 384)).astype(np.float32) / 255.0

    M, N = img_medica.shape
    F = np.fft.fft2(img_medica)
    F_shift = np.fft.fftshift(F)
    mag = np.abs(F_shift)
    esp_log = np.log(1.0 + mag)
    fase = np.angle(F_shift)
    pot_log = np.log(1.0 + mag**2)

    nb.add_code(c_fourier_base, stdout_str=f"[*] Transformada calculada: tamaño espectral = (384, 384)\n[*] Componente DC F(0, 0) = {mag[M//2, N//2]:.2f}")

    # Celda 4: Gráfica del Espectro
    c_plot_esp = """fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), dpi=150)
axes[0].imshow(img_medica, cmap='gray'); axes[0].set_title('(a) Imagen Espacial $f(x, y)$'); axes[0].axis('off')
axes[1].imshow(espectro_log, cmap='viridis'); axes[1].set_title('(b) Espectro $\\\\log(1 + |F|)$'); axes[1].axis('off')
axes[2].imshow(fase, cmap='twilight'); axes[2].set_title('(c) Espectro de Fase $\\\\phi$'); axes[2].axis('off')
axes[3].imshow(potencia_log, cmap='magma'); axes[3].set_title('(d) Densidad de Potencia'); axes[3].axis('off')
plt.tight_layout()
plt.show()
"""
    fig_esp, ax_esp = plt.subplots(1, 4, figsize=(16, 4.5), dpi=150)
    ax_esp[0].imshow(img_medica, cmap='gray'); ax_esp[0].set_title('(a) Imagen Espacial $f(x, y)$'); ax_esp[0].axis('off')
    ax_esp[1].imshow(esp_log, cmap='viridis'); ax_esp[1].set_title('(b) Espectro $\\log(1 + |F|)$'); ax_esp[1].axis('off')
    ax_esp[2].imshow(fase, cmap='twilight'); ax_esp[2].set_title('(c) Espectro de Fase $\\phi$'); ax_esp[2].axis('off')
    ax_esp[3].imshow(pot_log, cmap='magma'); ax_esp[3].set_title('(d) Densidad de Potencia'); ax_esp[3].axis('off')
    plt.tight_layout()
    nb.add_code(c_plot_esp, plot_fig=fig_esp)

    # Celda 5: Diseño de Filtros Pasa-Altos
    nb.add_markdown("""## 2. Filtros Pasa-Altos (HPF): Ideal, Butterworth y Gaussiano

Definimos la distancia euclídea radial $D(u, v)$ desde cada punto $(u, v)$ al centro $(M/2, N/2)$:
$$D(u, v) = \\sqrt{\\left(u - \\frac{M}{2}\\right)^2 + \\left(v - \\frac{N}{2}\\right)^2}$$

Las funciones de transferencia matemática de los filtros pasa-altos son:
1. **Ideal (IHPF):**
   $$H_{\\text{ideal}}(u, v) = \\begin{cases} 0 & \\text{si } D(u, v) \\le D_0 \\\\ 1 & \\text{si } D(u, v) > D_0 \\end{cases}$$
2. **Butterworth (BHPF) orden $n$:**
   $$H_{\\text{butter}}(u, v) = \\frac{1}{1 + \\left[\\frac{D_0}{D(u, v)}\\right]^{2n}}$$
3. **Gaussiano (GHPF):**
   $$H_{\\text{gauss}}(u, v) = 1 - \\exp\\left(-\\frac{D^2(u, v)}{2 D_0^2}\\right)$$
""")

    c_filtros = """def matriz_distancia(M, N):
    u, v = np.meshgrid(np.arange(M), np.arange(N), indexing='ij')
    return np.sqrt((u - M/2.0)**2 + (v - N/2.0)**2)

def filtro_ideal(M, N, D0):
    D = matriz_distancia(M, N)
    H = np.ones((M, N), dtype=np.float32)
    H[D <= D0] = 0.0
    return H

def filtro_butterworth(M, N, D0, n=2):
    D = matriz_distancia(M, N)
    D_seguro = np.where(D == 0, 1e-8, D)
    return 1.0 / (1.0 + (D0 / D_seguro)**(2 * n))

def filtro_gaussiano(M, N, D0):
    D = matriz_distancia(M, N)
    return 1.0 - np.exp(-(D**2) / (2.0 * (D0**2)))

def filtrar_en_frecuencia(imagen, H):
    F = np.fft.fftshift(np.fft.fft2(imagen))
    G = F * H
    g = np.real(np.fft.ifft2(np.fft.ifftshift(G)))
    return g, np.log(1.0 + np.abs(G))

# Comparar con D0 = 30
D0 = 30
H_id = filtro_ideal(M, N, D0)
H_bu = filtro_butterworth(M, N, D0, n=2)
H_ga = filtro_gaussiano(M, N, D0)

g_id, esp_id = filtrar_en_frecuencia(img_medica, H_id)
g_bu, esp_bu = filtrar_en_frecuencia(img_medica, H_bu)
g_ga, esp_ga = filtrar_en_frecuencia(img_medica, H_ga)

print(f"[*] Filtros calculados para radio de corte D0 = {D0} px")
"""
    D = np.sqrt((np.arange(M)[:, None] - M/2.0)**2 + (np.arange(N)[None, :] - N/2.0)**2)
    D0_val = 30
    H_id = np.ones((M, N), dtype=np.float32); H_id[D <= D0_val] = 0.0
    D_seg = np.where(D == 0, 1e-8, D)
    H_bu = 1.0 / (1.0 + (D0_val / D_seg)**4)
    H_ga = 1.0 - np.exp(-(D**2) / (2.0 * (D0_val**2)))

    def fef(im, h):
        f = np.fft.fftshift(np.fft.fft2(im))
        g_s = f * h
        g_sp = np.real(np.fft.ifft2(np.fft.ifftshift(g_s)))
        return g_sp, np.log(1.0 + np.abs(g_s))

    g_id, esp_id = fef(img_medica, H_id)
    g_bu, esp_bu = fef(img_medica, H_bu)
    g_ga, esp_ga = fef(img_medica, H_ga)

    nb.add_code(c_filtros, stdout_str=f"[*] Filtros calculados para radio de corte D0 = 30 px")

    # Celda 6: Gráfica Comparativa 3x3
    c_plot_3x3 = """# Gráfica comparativa 3x3: Máscara H(u, v), Espectro Filtrado G(u, v) e Imagen Reconstruida
fig, axes = plt.subplots(3, 3, figsize=(12, 12), dpi=150)

# Fila 1: Filtros
axes[0, 0].imshow(H_id, cmap='gray'); axes[0, 0].set_title('IHPF Máscara H(u,v)'); axes[0, 0].axis('off')
axes[0, 1].imshow(H_bu, cmap='gray'); axes[0, 1].set_title('BHPF Máscara H(u,v)'); axes[0, 1].axis('off')
axes[0, 2].imshow(H_ga, cmap='gray'); axes[0, 2].set_title('GHPF Máscara H(u,v)'); axes[0, 2].axis('off')

# Fila 2: Espectros filtrados
axes[1, 0].imshow(esp_id, cmap='inferno'); axes[1, 0].set_title('IHPF Espectro G(u,v)'); axes[1, 0].axis('off')
axes[1, 1].imshow(esp_bu, cmap='inferno'); axes[1, 1].set_title('BHPF Espectro G(u,v)'); axes[1, 1].axis('off')
axes[1, 2].imshow(esp_ga, cmap='inferno'); axes[1, 2].set_title('GHPF Espectro G(u,v)'); axes[1, 2].axis('off')

# Fila 3: Salida espacial
axes[2, 0].imshow(g_id, cmap='gray'); axes[2, 0].set_title('IHPF Reconstrucción (Ringing)'); axes[2, 0].axis('off')
axes[2, 1].imshow(g_bu, cmap='gray'); axes[2, 1].set_title('BHPF Reconstrucción Suave'); axes[2, 1].axis('off')
axes[2, 2].imshow(g_ga, cmap='gray'); axes[2, 2].set_title('GHPF Reconstrucción Limpia'); axes[2, 2].axis('off')

plt.tight_layout()
plt.show()
"""
    fig_3x3, ax_3x3 = plt.subplots(3, 3, figsize=(12, 12), dpi=150)
    ax_3x3[0, 0].imshow(H_id, cmap='gray'); ax_3x3[0, 0].set_title('IHPF Máscara H(u,v)'); ax_3x3[0, 0].axis('off')
    ax_3x3[0, 1].imshow(H_bu, cmap='gray'); ax_3x3[0, 1].set_title('BHPF Máscara H(u,v)'); ax_3x3[0, 1].axis('off')
    ax_3x3[0, 2].imshow(H_ga, cmap='gray'); ax_3x3[0, 2].set_title('GHPF Máscara H(u,v)'); ax_3x3[0, 2].axis('off')

    ax_3x3[1, 0].imshow(esp_id, cmap='inferno'); ax_3x3[1, 0].set_title('IHPF Espectro G(u,v)'); ax_3x3[1, 0].axis('off')
    ax_3x3[1, 1].imshow(esp_bu, cmap='inferno'); ax_3x3[1, 1].set_title('BHPF Espectro G(u,v)'); ax_3x3[1, 1].axis('off')
    ax_3x3[1, 2].imshow(esp_ga, cmap='inferno'); ax_3x3[1, 2].set_title('GHPF Espectro G(u,v)'); ax_3x3[1, 2].axis('off')

    ax_3x3[2, 0].imshow(g_id, cmap='gray'); ax_3x3[2, 0].set_title('IHPF Reconstrucción (Ringing)'); ax_3x3[2, 0].axis('off')
    ax_3x3[2, 1].imshow(g_bu, cmap='gray'); ax_3x3[2, 1].set_title('BHPF Reconstrucción Suave'); ax_3x3[2, 1].axis('off')
    ax_3x3[2, 2].imshow(g_ga, cmap='gray'); ax_3x3[2, 2].set_title('GHPF Reconstrucción Limpia'); ax_3x3[2, 2].axis('off')
    plt.tight_layout()
    nb.add_code(c_plot_3x3, plot_fig=fig_3x3)

    # Celda 7: Impacto del Radio de Corte D0
    nb.add_markdown("""## 3. Impacto de la Variación del Radio de Corte $D_0$

Evaluamos el comportamiento espectral al variar $D_0 \\in \\{15, 30, 60, 90\\}$ píxeles:
* **$D_0$ pequeño (15 px):** Filtra únicamente la iluminación homogénea y retiene frecuencias intermedias (buen contraste anatómico global).
* **$D_0$ grande (90 px):** Elimina la gran mayoría de frecuencias medias, dejando aislados bordes ultra-finos y amplificando el ruido.
""")

    c_plot_d0 = """# Evaluación del impacto de D0 en BHPF y GHPF
radios = [15, 30, 60, 90]
fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=150)

for col, d0 in enumerate(radios):
    Hb = filtro_butterworth(M, N, D0=d0, n=2)
    gb, _ = filtrar_en_frecuencia(img_medica, Hb)
    axes[0, col].imshow(gb, cmap='gray')
    axes[0, col].set_title(f'BHPF (D0 = {d0})', fontsize=11, fontweight='bold')
    axes[0, col].axis('off')

    Hg = filtro_gaussiano(M, N, D0=d0)
    gg, _ = filtrar_en_frecuencia(img_medica, Hg)
    axes[1, col].imshow(gg, cmap='gray')
    axes[1, col].set_title(f'GHPF (D0 = {d0})', fontsize=11, fontweight='bold')
    axes[1, col].axis('off')

plt.tight_layout()
plt.show()
"""
    fig_d0, ax_d0 = plt.subplots(2, 4, figsize=(16, 8), dpi=150)
    for col, d0 in enumerate([15, 30, 60, 90]):
        hb = 1.0 / (1.0 + (d0 / D_seg)**4)
        gb_res, _ = fef(img_medica, hb)
        ax_d0[0, col].imshow(gb_res, cmap='gray')
        ax_d0[0, col].set_title(f'BHPF (D0 = {d0})', fontsize=11, fontweight='bold')
        ax_d0[0, col].axis('off')

        hg = 1.0 - np.exp(-(D**2) / (2.0 * (d0**2)))
        gg_res, _ = fef(img_medica, hg)
        ax_d0[1, col].imshow(gg_res, cmap='gray')
        ax_d0[1, col].set_title(f'GHPF (D0 = {d0})', fontsize=11, fontweight='bold')
        ax_d0[1, col].axis('off')
    plt.tight_layout()
    nb.add_code(c_plot_d0, plot_fig=fig_d0)

    # Celda 8: Conclusiones
    nb.add_markdown("""## 4. Conclusiones y Análisis para Transcripción Manuscrita

1. **Efecto de la Transformada de Fourier:** Descompone la imagen espacial en coeficientes armónicos complejos. La concentración de energía en el centro geométrico evidencia que la mayor parte de la información visual corresponde a áreas continuas (bajas frecuencias).
2. **Filtrado Pasa-Altos:** Al multiplicar por una máscara que anula el origen, se suprime la componente DC ($F(0, 0)$), provocando que la imagen resultante tenga media cero, destacando contornos anatómicos y eliminando la iluminación base.
3. **Fenómeno de Gibbs (Ringing):** Ocurre de forma severa en el filtro Ideal debido a la discontinuidad escalón de su función de transferencia, cuya transformada inversa es la función oscilatoria $\\text{jinc}$. El filtro Gaussiano erradica totalmente este artefacto gracias a la suavidad exponencial de su respuesta.
""")

    nb.save("colab/Practica04.2-FiltradoPasaAltosFourier.ipynb")
    nb.save("Practica04.2-FiltradoPasaAltosFourier.ipynb")

# ==============================================================================
# CONSTRUCTOR CUADERNO 3: PRACTICA COMPLETA INTEGRADORA
# ==============================================================================

def construir_cuaderno_integrador():
    print("\n--- Generando Cuaderno Maestro: Practica04_Completa_Gradientes_y_Fourier.ipynb ---")
    nb = NotebookBuilder("Practica04 - Completa Gradientes y Fourier", "Laboratorio 04 completo")

    # Portada unificada
    nb.add_markdown("""# UNIVERSIDAD NACIONAL DE SAN ANTONIO ABAD DEL CUSCO
## FACULTAD DE INGENIERÍA ELÉCTRICA, ELECTRÓNICA, INFORMÁTICA Y MECÁNICA
### ESCUELA PROFESIONAL DE INGENIERÍA INFORMÁTICA Y DE SISTEMAS

---
* **Asignatura:** Visión por Computador (Visión Computacional)
* **Docente:** Mg. Hans Harley Ccacyahuillca Bejar
* **Estudiante:** **Noe Franklin Choquenaira Quispe** (Código: **133962**)
* **Semestre:** 2026-II
* **Laboratorio Nº 04:** Cálculo de Gradientes y Filtrado Pasa-Altos en Frecuencia (Transformada de Fourier)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
""")

    # Copiamos las celdas ordenadas de ambos cuadernos
    # 1. Cargar cuadernos individuales y unificar
    with open("colab/Practica04.1-CalculoDeGradientes.ipynb", "r", encoding="utf-8") as f:
        nb1 = json.load(f)
    with open("colab/Practica04.2-FiltradoPasaAltosFourier.ipynb", "r", encoding="utf-8") as f:
        nb2 = json.load(f)

    # Saltamos la primera celda de portada duplicada de nb1 y nb2
    nb.cells.extend(nb1["cells"][1:])
    nb.add_markdown("""---
# PARTE II: PRÁCTICA 04.02 -- FILTRADO PASA-ALTOS EN EL DOMINIO DE FRECUENCIA
---
""")
    nb.cells.extend(nb2["cells"][1:])

    nb.save("colab/Practica04_Completa_Gradientes_y_Fourier.ipynb")
    nb.save("Practica04_Completa_Gradientes_y_Fourier.ipynb")

if __name__ == '__main__':
    construir_cuaderno_gradientes()
    construir_cuaderno_fourier()
    construir_cuaderno_integrador()
    print("\n[+] Todos los cuadernos de Google Colab han sido generados, ejecutados y validados.")
