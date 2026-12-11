"""
Universidad Nacional de San Antonio Abad del Cusco (UNSAAC)
Facultad de Ingenieria Electrica, Electronica, Informatica y Mecanica
Escuela Profesional de Ingenieria Informatica y de Sistemas
Curso: Vision por Computador (Vision Computacional) 2026-II
Docente: Mg. Hans Harley Ccacyahuillca Bejar
Estudiante: Noe Franklin Choquenaira Quispe (Codigo: 133962)

PRACTICA 04.01: Cinco Metodos Distintos para el Calculo del Gradiente
1. Operador Sobel (3x3)
2. Operador Prewitt (3x3)
3. Operador Roberts Cross (2x2)
4. Operador Scharr (3x3)
5. Diferencias Centrales 1D / Gradiente Morfologico de Beucher
"""

import os
import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.signal import convolve2d

def crear_fantoma_medico(ancho=384, alto=384):
    """
    Genera un fantoma sintetico tipo TC/RM cerebral de alta definicion (Shepp-Logan modificado)
    para benchmarking estandarizado de gradientes y filtrado de frecuencias.
    """
    img = np.zeros((alto, ancho), dtype=np.float32)
    cy, cx = alto / 2.0, ancho / 2.0

    # 1. Calota craneal (bueso cortical, alta densidad / intensidad)
    y, x = np.ogrid[:alto, :ancho]
    elipse_craneo = ((x - cx) / (ancho * 0.42))**2 + ((y - cy) / (alto * 0.46))**2 <= 1.0
    img[elipse_craneo] = 0.95

    # 2. Espacio dural / diploe
    elipse_dura = ((x - cx) / (ancho * 0.39))**2 + ((y - cy) / (alto * 0.43))**2 <= 1.0
    img[elipse_dura] = 0.20

    # 3. Parenquima cerebral (Sustancia gris y blanca)
    elipse_cerebro = ((x - cx) / (ancho * 0.37))**2 + ((y - cy) / (alto * 0.41))**2 <= 1.0
    img[elipse_cerebro] = 0.55

    # 4. Ventriculos laterales (LCR, hipointenso en T1 / hiperintenso en T2)
    v_izq = ((x - (cx - ancho*0.08)) / (ancho * 0.05))**2 + ((y - cy) / (alto * 0.16))**2 <= 1.0
    v_der = ((x - (cx + ancho*0.08)) / (ancho * 0.05))**2 + ((y - cy) / (alto * 0.16))**2 <= 1.0
    img[v_izq] = 0.15
    img[v_der] = 0.15

    # 5. Lesion / Tumor de contraste (hiperintenso circular)
    tumor = ((x - (cx + ancho*0.18)) / (ancho * 0.06))**2 + ((y - (cy - alto*0.12)) / (alto * 0.06))**2 <= 1.0
    img[tumor] = 0.90

    # 6. Circunvoluciones y surcos cerebrales finos
    surcos = np.sin(x / 6.0) * np.cos(y / 6.0)
    img[elipse_cerebro] += 0.08 * surcos[elipse_cerebro]

    # Normalizar estrictamente a [0, 1]
    img = np.clip(img, 0.0, 1.0)
    return img

def convolucion_2d(imagen, kernel, mode='same', boundary='symm'):
    """
    Aplica convolucion bidimensional rigurosa mediante scipy.signal.convolve2d
    garantizando condiciones de contorno simetricas (sin artefactos de borde).
    """
    return convolve2d(imagen, kernel, mode=mode, boundary=boundary)

# ==============================================================================
# DEFINICION DE LOS 5 METODOS DE GRADIENTE
# ==============================================================================

def gradiente_sobel(imagen):
    """
    Metodo 1: Operador Sobel (3x3)
    Diferenciacion central con suavizado gaussiano triangular ortogonal [1, 2, 1]^T.
    """
    Kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float32) / 4.0
    Ky = np.array([[-1, -2, -1],
                   [ 0,  0,  0],
                   [ 1,  2,  1]], dtype=np.float32) / 4.0
    
    Gx = convolucion_2d(imagen, Kx)
    Gy = convolucion_2d(imagen, Ky)
    magnitud = np.sqrt(Gx**2 + Gy**2)
    orientacion = np.arctan2(Gy, Gx)
    return Gx, Gy, magnitud, orientacion, Kx, Ky

def gradiente_prewitt(imagen):
    """
    Metodo 2: Operador Prewitt (3x3)
    Diferenciacion central con suavizado uniforme promediador ortogonal [1, 1, 1]^T.
    """
    Kx = np.array([[-1, 0, 1],
                   [-1, 0, 1],
                   [-1, 0, 1]], dtype=np.float32) / 3.0
    Ky = np.array([[-1, -1, -1],
                   [ 0,  0,  0],
                   [ 1,  1,  1]], dtype=np.float32) / 3.0
    
    Gx = convolucion_2d(imagen, Kx)
    Gy = convolucion_2d(imagen, Ky)
    magnitud = np.sqrt(Gx**2 + Gy**2)
    orientacion = np.arctan2(Gy, Gx)
    return Gx, Gy, magnitud, orientacion, Kx, Ky

def gradiente_roberts(imagen):
    """
    Metodo 3: Operador Roberts Cross (2x2)
    Diferencias finitas a lo largo de las diagonales principales (45 y 135 grados).
    """
    Kx = np.array([[ 1,  0],
                   [ 0, -1]], dtype=np.float32)
    Ky = np.array([[ 0,  1],
                   [-1,  0]], dtype=np.float32)
    
    Gx = convolucion_2d(imagen, Kx)
    Gy = convolucion_2d(imagen, Ky)
    magnitud = np.sqrt(Gx**2 + Gy**2)
    orientacion = np.arctan2(Gy, Gx)
    return Gx, Gy, magnitud, orientacion, Kx, Ky

def gradiente_scharr(imagen):
    """
    Metodo 4: Operador Scharr (3x3)
    Optimizacion espectral de primer orden para maxima isotropia rotacional (coeficientes 3 y 10).
    """
    Kx = np.array([[-3,  0,  3],
                   [-10, 0, 10],
                   [-3,  0,  3]], dtype=np.float32) / 32.0
    Ky = np.array([[-3, -10, -3],
                   [ 0,   0,  0],
                   [ 3,  10,  3]], dtype=np.float32) / 32.0
    
    Gx = convolucion_2d(imagen, Kx)
    Gy = convolucion_2d(imagen, Ky)
    magnitud = np.sqrt(Gx**2 + Gy**2)
    orientacion = np.arctan2(Gy, Gx)
    return Gx, Gy, magnitud, orientacion, Kx, Ky

def gradiente_diferencias_centrales(imagen):
    """
    Metodo 5: Diferencias Finitas Centrales 1D en 2D (3x3)
    Aproximacion de Taylor de orden O(h^2) sin suavizado ortogonal.
    """
    Kx = np.array([[ 0,  0, 0],
                   [-1,  0, 1],
                   [ 0,  0, 0]], dtype=np.float32) / 2.0
    Ky = np.array([[ 0, -1, 0],
                   [ 0,  0, 0],
                   [ 0,  1, 0]], dtype=np.float32) / 2.0
    
    Gx = convolucion_2d(imagen, Kx)
    Gy = convolucion_2d(imagen, Ky)
    magnitud = np.sqrt(Gx**2 + Gy**2)
    orientacion = np.arctan2(Gy, Gx)
    return Gx, Gy, magnitud, orientacion, Kx, Ky

def gradiente_morfologico_beucher(imagen, ksize=3):
    """
    Metodo Complementario / No Lineal: Gradiente Morfologico de Beucher
    G_morf(f) = Dilatacion(f, B) - Erosion(f, B)
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    dilatada = cv2.dilate(imagen, kernel)
    erosionada = cv2.erode(imagen, kernel)
    return dilatada - erosionada

# ==============================================================================
# PIPELINE EXPERIMENTAL Y GENERACION DE GRAFICAS
# ==============================================================================

def ejecutar_practica_04_01():
    print("=" * 78)
    print("EJECUTANDO PRACTICA 04.01: CALCULO DE GRADIENTES CON 5 METODOS DISTINTOS")
    print("=" * 78)

    os.makedirs('img', exist_ok=True)

    # 1. Cargar imagen (medica fantoma o retiniana real si existe)
    if os.path.exists('img/retina.png'):
        print("[*] Cargando imagen retiniana medica STARE img/retina.png...")
        img_color = cv2.imread('img/retina.png')
        img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        # Redimensionar ligeramente para procesamiento rapido y uniforme
        img_gray = cv2.resize(img_gray, (384, 384))
    else:
        print("[*] Generando fantoma cerebral sintetico TC/RM...")
        img_gray = crear_fantoma_medico(384, 384)

    # Tambien generamos el fantoma cerebral para reporte comparativo dual
    fantoma = crear_fantoma_medico(384, 384)

    # 2. Aplicar los 5 metodos sobre la imagen de prueba
    metodos = [
        ("Sobel (3x3)", gradiente_sobel),
        ("Prewitt (3x3)", gradiente_prewitt),
        ("Roberts Cross (2x2)", gradiente_roberts),
        ("Scharr (3x3)", gradiente_scharr),
        ("Dif. Centrales (3x3)", gradiente_diferencias_centrales)
    ]

    resultados = {}
    print(f"\n{'Metodo':<25} | {'Magnitud Max':<14} | {'Magnitud Media':<14} | {'Varianza':<14}")
    print("-" * 72)

    for nombre, func in metodos:
        Gx, Gy, mag, ori, Kx, Ky = func(img_gray)
        resultados[nombre] = {
            'Gx': Gx, 'Gy': Gy, 'mag': mag, 'ori': ori, 'Kx': Kx, 'Ky': Ky
        }
        print(f"{nombre:<25} | {np.max(mag):<14.4f} | {np.mean(mag):<14.4f} | {np.var(mag):<14.6f}")

    # Gradiente Morfologico de Beucher
    grad_morf = gradiente_morfologico_beucher(img_gray, 3)

    # -------------------------------------------------------------------------
    # FIGURA 1: Comparacion de las 5 Magnitudes de Gradiente + Morfologico
    # -------------------------------------------------------------------------
    plt.figure(figsize=(14, 9), dpi=300)
    plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
    
    plt.subplot(2, 3, 1)
    plt.imshow(img_gray, cmap='gray')
    plt.title('(a) Imagen Original $f(x, y)$', fontsize=11, fontweight='bold', pad=8)
    plt.axis('off')

    plt.subplot(2, 3, 2)
    plt.imshow(resultados["Sobel (3x3)"]['mag'], cmap='inferno')
    plt.title('(b) Metodo 1: Sobel ($3\\times 3$)', fontsize=11, fontweight='bold', pad=8)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.axis('off')

    plt.subplot(2, 3, 3)
    plt.imshow(resultados["Prewitt (3x3)"]['mag'], cmap='inferno')
    plt.title('(c) Metodo 2: Prewitt ($3\\times 3$)', fontsize=11, fontweight='bold', pad=8)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.axis('off')

    plt.subplot(2, 3, 4)
    plt.imshow(resultados["Roberts Cross (2x2)"]['mag'], cmap='inferno')
    plt.title('(d) Metodo 3: Roberts Cross ($2\\times 2$)', fontsize=11, fontweight='bold', pad=8)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.axis('off')

    plt.subplot(2, 3, 5)
    plt.imshow(resultados["Scharr (3x3)"]['mag'], cmap='inferno')
    plt.title('(e) Metodo 4: Scharr Isotropico ($3\\times 3$)', fontsize=11, fontweight='bold', pad=8)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.axis('off')

    plt.subplot(2, 3, 6)
    plt.imshow(resultados["Dif. Centrales (3x3)"]['mag'], cmap='inferno')
    plt.title('(f) Metodo 5: Dif. Centrales ($3\\times 3$)', fontsize=11, fontweight='bold', pad=8)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.axis('off')

    plt.tight_layout()
    plt.savefig('img/fig_gradientes_5metodos_comparacion.png', bbox_inches='tight')
    plt.close()
    print("[+] Guardado: img/fig_gradientes_5metodos_comparacion.png")

    # -------------------------------------------------------------------------
    # FIGURA 2: Descomposicion Vectorial (Gx, Gy, Magnitud, Orientacion) Sobel & Scharr
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=300)
    
    # Fila 1: Sobel
    s_gx = resultados["Sobel (3x3)"]['Gx']
    s_gy = resultados["Sobel (3x3)"]['Gy']
    s_mag = resultados["Sobel (3x3)"]['mag']
    s_ori = resultados["Sobel (3x3)"]['ori']

    im0 = axes[0, 0].imshow(s_gx, cmap='coolwarm', vmin=-np.max(np.abs(s_gx)), vmax=np.max(np.abs(s_gx)))
    axes[0, 0].set_title('Sobel: $G_x$ (Bordes Verticales)', fontsize=10, fontweight='bold')
    axes[0, 0].axis('off')
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

    im1 = axes[0, 1].imshow(s_gy, cmap='coolwarm', vmin=-np.max(np.abs(s_gy)), vmax=np.max(np.abs(s_gy)))
    axes[0, 1].set_title('Sobel: $G_y$ (Bordes Horizontales)', fontsize=10, fontweight='bold')
    axes[0, 1].axis('off')
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    im2 = axes[0, 2].imshow(s_mag, cmap='magma')
    axes[0, 2].set_title('Sobel: Magnitud $|\\nabla f|$', fontsize=10, fontweight='bold')
    axes[0, 2].axis('off')
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)

    im3 = axes[0, 3].imshow(s_ori, cmap='hsv', vmin=-np.pi, vmax=np.pi)
    axes[0, 3].set_title('Sobel: Direccion $\\theta \\in [-\\pi, \\pi]$', fontsize=10, fontweight='bold')
    axes[0, 3].axis('off')
    plt.colorbar(im3, ax=axes[0, 3], fraction=0.046, pad=0.04)

    # Fila 2: Scharr
    sc_gx = resultados["Scharr (3x3)"]['Gx']
    sc_gy = resultados["Scharr (3x3)"]['Gy']
    sc_mag = resultados["Scharr (3x3)"]['mag']
    sc_ori = resultados["Scharr (3x3)"]['ori']

    im4 = axes[1, 0].imshow(sc_gx, cmap='coolwarm', vmin=-np.max(np.abs(sc_gx)), vmax=np.max(np.abs(sc_gx)))
    axes[1, 0].set_title('Scharr: $G_x$ (Bordes Verticales)', fontsize=10, fontweight='bold')
    axes[1, 0].axis('off')
    plt.colorbar(im4, ax=axes[1, 0], fraction=0.046, pad=0.04)

    im5 = axes[1, 1].imshow(sc_gy, cmap='coolwarm', vmin=-np.max(np.abs(sc_gy)), vmax=np.max(np.abs(sc_gy)))
    axes[1, 1].set_title('Scharr: $G_y$ (Bordes Horizontales)', fontsize=10, fontweight='bold')
    axes[1, 1].axis('off')
    plt.colorbar(im5, ax=axes[1, 1], fraction=0.046, pad=0.04)

    im6 = axes[1, 2].imshow(sc_mag, cmap='magma')
    axes[1, 2].set_title('Scharr: Magnitud $|\\nabla f|$', fontsize=10, fontweight='bold')
    axes[1, 2].axis('off')
    plt.colorbar(im6, ax=axes[1, 2], fraction=0.046, pad=0.04)

    im7 = axes[1, 3].imshow(sc_ori, cmap='hsv', vmin=-np.pi, vmax=np.pi)
    axes[1, 3].set_title('Scharr: Direccion $\\theta \\in [-\\pi, \\pi]$', fontsize=10, fontweight='bold')
    axes[1, 3].axis('off')
    plt.colorbar(im7, ax=axes[1, 3], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig('img/fig_gradientes_componentes_gx_gy.png', bbox_inches='tight')
    plt.close()
    print("[+] Guardado: img/fig_gradientes_componentes_gx_gy.png")

    # -------------------------------------------------------------------------
    # FIGURA 3: Perfil 1D Comparativo Transversal de los Gradientes
    # -------------------------------------------------------------------------
    plt.figure(figsize=(12, 5), dpi=300)
    fila_corte = img_gray.shape[0] // 2
    x_coords = np.arange(img_gray.shape[1])

    plt.plot(x_coords, img_gray[fila_corte, :], 'k--', label='Perfil Original $f(x, y_0)$', linewidth=1.5)
    plt.plot(x_coords, resultados["Sobel (3x3)"]['mag'][fila_corte, :], label='Sobel (3x3)', color='blue', linewidth=1.8)
    plt.plot(x_coords, resultados["Prewitt (3x3)"]['mag'][fila_corte, :], label='Prewitt (3x3)', color='green', linewidth=1.4)
    plt.plot(x_coords, resultados["Roberts Cross (2x2)"]['mag'][fila_corte, :], label='Roberts (2x2)', color='red', linestyle=':', linewidth=1.4)
    plt.plot(x_coords, resultados["Scharr (3x3)"]['mag'][fila_corte, :], label='Scharr (3x3)', color='purple', linewidth=1.8)
    plt.plot(x_coords, resultados["Dif. Centrales (3x3)"]['mag'][fila_corte, :], label='Dif. Centrales', color='orange', linestyle='-.', linewidth=1.4)

    plt.title(f'Perfil Transversal de Intensidad y Gradientes en $y = {fila_corte}$', fontsize=12, fontweight='bold', pad=10)
    plt.xlabel('Coordenada Espacial $x$ (píxeles)', fontsize=11)
    plt.ylabel('Amplitud Normalizada', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='upper right', framealpha=0.9)
    plt.tight_layout()
    plt.savefig('img/fig_gradientes_perfil_transversal.png', bbox_inches='tight')
    plt.close()
    print("[+] Guardado: img/fig_gradientes_perfil_transversal.png")

    # -------------------------------------------------------------------------
    # FIGURA 4: Fantoma Cerebral TC/RM con los 5 Gradientes
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), dpi=300)
    axes[0, 0].imshow(fantoma, cmap='bone')
    axes[0, 0].set_title('(a) Fantoma Cerebral TC/RM', fontsize=11, fontweight='bold')
    axes[0, 0].axis('off')

    _, _, m_sob, _, _, _ = gradiente_sobel(fantoma)
    axes[0, 1].imshow(m_sob, cmap='inferno')
    axes[0, 1].set_title('(b) Sobel en Fantoma', fontsize=11, fontweight='bold')
    axes[0, 1].axis('off')

    _, _, m_pre, _, _, _ = gradiente_prewitt(fantoma)
    axes[0, 2].imshow(m_pre, cmap='inferno')
    axes[0, 2].set_title('(c) Prewitt en Fantoma', fontsize=11, fontweight='bold')
    axes[0, 2].axis('off')

    _, _, m_rob, _, _, _ = gradiente_roberts(fantoma)
    axes[1, 0].imshow(m_rob, cmap='inferno')
    axes[1, 0].set_title('(d) Roberts en Fantoma', fontsize=11, fontweight='bold')
    axes[1, 0].axis('off')

    _, _, m_sch, _, _, _ = gradiente_scharr(fantoma)
    axes[1, 1].imshow(m_sch, cmap='inferno')
    axes[1, 1].set_title('(e) Scharr en Fantoma', fontsize=11, fontweight='bold')
    axes[1, 1].axis('off')

    _, _, m_cen, _, _, _ = gradiente_diferencias_centrales(fantoma)
    axes[1, 2].imshow(m_cen, cmap='inferno')
    axes[1, 2].set_title('(f) Dif. Centrales en Fantoma', fontsize=11, fontweight='bold')
    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.savefig('img/fig_gradientes_fantoma_cerebral.png', bbox_inches='tight')
    plt.close()
    print("[+] Guardado: img/fig_gradientes_fantoma_cerebral.png")

    print("[*] Practica 04.01 finalizada exitosamente.\n")

if __name__ == '__main__':
    ejecutar_practica_04_01()
