"""
Universidad Nacional de San Antonio Abad del Cusco (UNSAAC)
Facultad de Ingenieria Electrica, Electronica, Informatica y Mecanica
Escuela Profesional de Ingenieria Informatica y de Sistemas
Curso: Vision por Computador (Vision Computacional) 2026-II
Docente: Mg. Hans Harley Ccacyahuillca Bejar
Estudiante: Noe Franklin Choquenaira Quispe (Codigo: 133962)

PRACTICA 04.02: Filtrado Pasa-Altos en el Dominio de Frecuencia (Transformada de Fourier)
- FFT2, fftshift, ifftshift, IFFT2
- Visualizacion del Espectro de Magnitud en Escala Logaritmica
- Diseno e Implementacion de Filtros Pasa-Altos:
    1. Filtro Pasa-Altos Ideal (IHPF)
    2. Filtro Pasa-Altos Butterworth (BHPF)
    3. Filtro Pasa-Altos Gaussiano (GHPF)
- Analisis del Impacto del Radio de Corte D0 y Fenomeno de Gibbs (Ringing)
"""

import os
import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt

def crear_fantoma_medico(ancho=384, alto=384):
    """
    Genera un fantoma sintetico tipo TC/RM cerebral de alta definicion (Shepp-Logan modificado)
    para benchmarking de filtrado espectral en frecuencia.
    """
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

# ==============================================================================
# FORMULACION DE MATRICES DE DISTANCIA Y FILTROS EN FRECUENCIA
# ==============================================================================

def matriz_distancia_frecuencia(M, N):
    """
    Calcula la matriz D(u, v) de distancia Euclidea desde cada coordenada de frecuencia
    (u, v) hacia el centro espectral (M/2, N/2).
    """
    u = np.arange(M)
    v = np.arange(N)
    u_idx, v_idx = np.meshgrid(u, v, indexing='ij')
    
    # Centro trasladado por fftshift
    u0 = M / 2.0
    v0 = N / 2.0
    
    D = np.sqrt((u_idx - u0)**2 + (v_idx - v0)**2)
    return D

def filtro_pasa_altos_ideal(M, N, D0):
    """
    Filtro Pasa-Altos Ideal (IHPF):
    H(u, v) = 0 si D(u, v) <= D0, 1 si D(u, v) > D0
    """
    D = matriz_distancia_frecuencia(M, N)
    H = np.ones((M, N), dtype=np.float32)
    H[D <= D0] = 0.0
    return H

def filtro_pasa_altos_butterworth(M, N, D0, n=2):
    """
    Filtro Pasa-Altos Butterworth (BHPF) de orden n:
    H(u, v) = 1 / (1 + (D0 / D(u, v))^(2n))
    """
    D = matriz_distancia_frecuencia(M, N)
    # Evitar division por cero en el origen exacto
    D_seguro = np.where(D == 0, 1e-8, D)
    H = 1.0 / (1.0 + (D0 / D_seguro)**(2 * n))
    return H.astype(np.float32)

def filtro_pasa_altos_gaussiano(M, N, D0):
    """
    Filtro Pasa-Altos Gaussiano (GHPF):
    H(u, v) = 1 - exp(- D^2(u, v) / (2 * D0^2))
    """
    D = matriz_distancia_frecuencia(M, N)
    H = 1.0 - np.exp(-(D**2) / (2.0 * (D0**2)))
    return H.astype(np.float32)

# ==============================================================================
# PIPELINE COMPLETO DE TRANSFORMACION Y FILTRADO ESPECTRAL
# ==============================================================================

def aplicar_filtrado_espectral(imagen_float, mascara_H):
    """
    Ejecuta el ciclo cerrado de filtrado en el dominio de frecuencia:
    1. TFD 2D (FFT2)
    2. Centrado espectral (fftshift)
    3. Multiplicacion puntual espectro * filtro: G(u, v) = F(u, v) * H(u, v)
    4. Deshacer centrado (ifftshift)
    5. TFI 2D (IFFT2)
    6. Extraccion de la parte real
    """
    # 1. Transformada de Fourier
    F = np.fft.fft2(imagen_float)
    
    # 2. Centrado de frecuencias
    F_shift = np.fft.fftshift(F)
    
    # 3. Filtrado
    G_shift = F_shift * mascara_H
    
    # 4. Deshacer centrado
    G = np.fft.ifftshift(G_shift)
    
    # 5. Transformada Inversa
    g = np.fft.ifft2(G)
    
    # 6. Parte real (la componente imaginaria es ruido numerico residual O(1e-16))
    g_real = np.real(g)
    
    # Espectros logaritmicos para visualizacion
    espectro_original = np.log(1.0 + np.abs(F_shift))
    espectro_filtrado = np.log(1.0 + np.abs(G_shift))
    
    return g_real, espectro_original, espectro_filtrado

# ==============================================================================
# PIPELINE EXPERIMENTAL Y GENERACION DE GRAFICAS
# ==============================================================================

def ejecutar_practica_04_02():
    print("=" * 78)
    print("EJECUTANDO PRACTICA 04.02: FILTRADO PASA-ALTOS EN EL DOMINIO DE FRECUENCIA")
    print("=" * 78)

    os.makedirs('img', exist_ok=True)

    # 1. Cargar imagen medica
    if os.path.exists('img/retina.png'):
        print("[*] Cargando imagen retiniana medica STARE...")
        img_color = cv2.imread('img/retina.png')
        img_medica = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        img_medica = cv2.resize(img_medica, (384, 384))
    else:
        print("[*] Generando fantoma cerebral sintetico...")
        img_medica = crear_fantoma_medico(384, 384)

    fantoma = crear_fantoma_medico(384, 384)
    M, N = img_medica.shape

    # -------------------------------------------------------------------------
    # FIGURA 1: Fundamento Espectral (Imagen Espacial, Magnitud, Fase, Potencia)
    # -------------------------------------------------------------------------
    F = np.fft.fft2(img_medica)
    F_shift = np.fft.fftshift(F)
    mag = np.abs(F_shift)
    espectro_log = np.log(1.0 + mag)
    fase = np.angle(F_shift)
    potencia = mag**2
    potencia_log = np.log(1.0 + potencia)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), dpi=300)
    axes[0].imshow(img_medica, cmap='gray')
    axes[0].set_title('(a) Dominio Espacial $f(x, y)$', fontsize=10, fontweight='bold')
    axes[0].axis('off')

    im1 = axes[1].imshow(espectro_log, cmap='viridis')
    axes[1].set_title('(b) Espectro Magnitud $\\log(1 + |F(u, v)|)$', fontsize=10, fontweight='bold')
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(fase, cmap='twilight', vmin=-np.pi, vmax=np.pi)
    axes[2].set_title('(c) Espectro de Fase $\\phi(u, v)$', fontsize=10, fontweight='bold')
    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    im3 = axes[3].imshow(potencia_log, cmap='magma')
    axes[3].set_title('(d) Densidad Espectral Potencia $P(u, v)$', fontsize=10, fontweight='bold')
    axes[3].axis('off')
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig('img/fig_fourier_fundamento_espectral.png', bbox_inches='tight')
    plt.close()
    print("[+] Guardado: img/fig_fourier_fundamento_espectral.png")

    # -------------------------------------------------------------------------
    # FIGURA 2: Comparacion de Filtros Pasa-Altos (Ideal, Butterworth, Gaussiano)
    # -------------------------------------------------------------------------
    D0_fijo = 30
    H_ideal = filtro_pasa_altos_ideal(M, N, D0=D0_fijo)
    H_butter = filtro_pasa_altos_butterworth(M, N, D0=D0_fijo, n=2)
    H_gauss = filtro_pasa_altos_gaussiano(M, N, D0=D0_fijo)

    g_ideal, _, esp_ideal = aplicar_filtrado_espectral(img_medica, H_ideal)
    g_butter, _, esp_butter = aplicar_filtrado_espectral(img_medica, H_butter)
    g_gauss, _, esp_gauss = aplicar_filtrado_espectral(img_medica, H_gauss)

    fig, axes = plt.subplots(3, 3, figsize=(12, 12), dpi=300)

    # Fila 1: Mascaras de frecuencia H(u, v)
    axes[0, 0].imshow(H_ideal, cmap='gray')
    axes[0, 0].set_title(f'IHPF: Máscara $H(u,v)$ ($D_0={D0_fijo}$)', fontsize=10, fontweight='bold')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(H_butter, cmap='gray')
    axes[0, 1].set_title(f'BHPF: Máscara $H(u,v)$ ($D_0={D0_fijo}, n=2$)', fontsize=10, fontweight='bold')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(H_gauss, cmap='gray')
    axes[0, 2].set_title(f'GHPF: Máscara $H(u,v)$ ($D_0={D0_fijo}$)', fontsize=10, fontweight='bold')
    axes[0, 2].axis('off')

    # Fila 2: Espectro filtrado G(u, v)
    axes[1, 0].imshow(esp_ideal, cmap='inferno')
    axes[1, 0].set_title('IHPF: Espectro Filtrado', fontsize=10, fontweight='bold')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(esp_butter, cmap='inferno')
    axes[1, 1].set_title('BHPF: Espectro Filtrado', fontsize=10, fontweight='bold')
    axes[1, 1].axis('off')

    axes[1, 2].imshow(esp_gauss, cmap='inferno')
    axes[1, 2].set_title('GHPF: Espectro Filtrado', fontsize=10, fontweight='bold')
    axes[1, 2].axis('off')

    # Fila 3: Imagen Reconstruida en Dominio Espacial
    axes[2, 0].imshow(g_ideal, cmap='gray')
    axes[2, 0].set_title('IHPF: Reconstrucción (Ringing visible)', fontsize=10, fontweight='bold')
    axes[2, 0].axis('off')

    axes[2, 1].imshow(g_butter, cmap='gray')
    axes[2, 1].set_title('BHPF: Reconstrucción Suave', fontsize=10, fontweight='bold')
    axes[2, 1].axis('off')

    axes[2, 2].imshow(g_gauss, cmap='gray')
    axes[2, 2].set_title('GHPF: Reconstrucción Limpia', fontsize=10, fontweight='bold')
    axes[2, 2].axis('off')

    plt.tight_layout()
    plt.savefig('img/fig_fourier_comparacion_3filtros.png', bbox_inches='tight')
    plt.close()
    print("[+] Guardado: img/fig_fourier_comparacion_3filtros.png")

    # -------------------------------------------------------------------------
    # FIGURA 3: Impacto del Radio de Corte D0 (D0 = 15, 30, 60, 90) en BHPF y GHPF
    # -------------------------------------------------------------------------
    radios = [15, 30, 60, 90]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=300)

    for col, d0 in enumerate(radios):
        # Butterworth
        Hb = filtro_pasa_altos_butterworth(M, N, D0=d0, n=2)
        gb, _, _ = aplicar_filtrado_espectral(img_medica, Hb)
        axes[0, col].imshow(gb, cmap='gray')
        axes[0, col].set_title(f'BHPF con $D_0 = {d0}$ px', fontsize=10, fontweight='bold')
        axes[0, col].axis('off')

        # Gaussiano
        Hg = filtro_pasa_altos_gaussiano(M, N, D0=d0)
        gg, _, _ = aplicar_filtrado_espectral(img_medica, Hg)
        axes[1, col].imshow(gg, cmap='gray')
        axes[1, col].set_title(f'GHPF con $D_0 = {d0}$ px', fontsize=10, fontweight='bold')
        axes[1, col].axis('off')

    plt.tight_layout()
    plt.savefig('img/fig_fourier_impacto_radio_corte_D0.png', bbox_inches='tight')
    plt.close()
    print("[+] Guardado: img/fig_fourier_impacto_radio_corte_D0.png")

    # -------------------------------------------------------------------------
    # FIGURA 4: Estudio del Fenomeno de Gibbs / Ringing (Zoom y Perfil 1D)
    # -------------------------------------------------------------------------
    plt.figure(figsize=(13, 5), dpi=300)
    fila_estudio = M // 2

    plt.subplot(1, 2, 1)
    # Perfil radial de respuesta en frecuencia H(D)
    r = np.linspace(0, 100, 500)
    H_rad_ideal = np.where(r > 30, 1.0, 0.0)
    H_rad_butter = 1.0 / (1.0 + (30.0 / np.where(r == 0, 1e-8, r))**(2 * 2))
    H_rad_gauss = 1.0 - np.exp(-(r**2) / (2.0 * (30**2)))

    plt.plot(r, H_rad_ideal, 'r-', label='IHPF (Ideal, Discontinuo)', linewidth=2.0)
    plt.plot(r, H_rad_butter, 'b--', label='BHPF (Butterworth, $n=2$)', linewidth=2.0)
    plt.plot(r, H_rad_gauss, 'g-.', label='GHPF (Gaussiano, Suave)', linewidth=2.0)
    plt.axvline(30, color='gray', linestyle=':', label='Radio de corte $D_0 = 30$')
    plt.title('(a) Función de Transferencia Radial $H(D)$', fontsize=11, fontweight='bold', pad=8)
    plt.xlabel('Distancia al Centro de Frecuencia $D$ (píxeles)', fontsize=10)
    plt.ylabel('Ganancia $H(D)$', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(framealpha=0.9)

    plt.subplot(1, 2, 2)
    # Perfil transversal espacial que exhibe oscilaciones de Gibbs
    x_coords = np.arange(N)
    plt.plot(x_coords, g_ideal[fila_estudio, :], 'r-', label='IHPF (Ripples de Gibbs)', alpha=0.8, linewidth=1.4)
    plt.plot(x_coords, g_butter[fila_estudio, :], 'b--', label='BHPF (Atenuado)', alpha=0.8, linewidth=1.4)
    plt.plot(x_coords, g_gauss[fila_estudio, :], 'g-', label='GHPF (Sin oscilaciones)', linewidth=1.6)
    plt.title(f'(b) Perfil Espacial Filtrado en Fila $y = {fila_estudio}$', fontsize=11, fontweight='bold', pad=8)
    plt.xlabel('Coordenada Espacial $x$ (píxeles)', fontsize=10)
    plt.ylabel('Intensidad de Salida', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(framealpha=0.9)

    plt.tight_layout()
    plt.savefig('img/fig_fourier_fenomeno_gibbs_perfil.png', bbox_inches='tight')
    plt.close()
    print("[+] Guardado: img/fig_fourier_fenomeno_gibbs_perfil.png")

    # -------------------------------------------------------------------------
    # FIGURA 5: Filtrado Espectral en Fantoma Cerebral TC/RM
    # -------------------------------------------------------------------------
    g_fantoma_g, _, esp_fantoma = aplicar_filtrado_espectral(fantoma, H_gauss)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), dpi=300)
    axes[0].imshow(fantoma, cmap='bone')
    axes[0].set_title('(a) Fantoma TC/RM Original', fontsize=10, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(esp_fantoma, cmap='inferno')
    axes[1].set_title('(b) Espectro Filtrado GHPF', fontsize=10, fontweight='bold')
    axes[1].axis('off')

    axes[2].imshow(g_fantoma_g, cmap='bone')
    axes[2].set_title('(c) Resalte de Bordes y Estructuras Finas', fontsize=10, fontweight='bold')
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig('img/fig_fourier_fantoma_cerebral.png', bbox_inches='tight')
    plt.close()
    print("[+] Guardado: img/fig_fourier_fantoma_cerebral.png")

    print("[*] Practica 04.02 finalizada exitosamente.\n")

if __name__ == '__main__':
    ejecutar_practica_04_02()
