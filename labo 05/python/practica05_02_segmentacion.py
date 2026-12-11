"""
UNIVERSIDAD NACIONAL DE SAN ANTONIO ABAD DEL CUSCO (UNSAAC)
Facultad de Ingeniería Eléctrica, Electrónica, Informática y Mecánica
Escuela Profesional de Ingeniería Informática y de Sistemas
Visión por Computador — Semestre 2026-II

Práctica 05.02: Comparación de Tres Algoritmos de Segmentación
(Felzenszwalb, SLIC y Watershed)
Docente: Mg. Hans Harley Ccacyahuillca Bejar
Estudiante: Noe Franklin Choquenaira Quispe (Código: 133962)
"""

import os
import sys
import time
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.segmentation import felzenszwalb, slic, mark_boundaries
from skimage.color import label2rgb

def encontrar_imagen(nombre_archivo):
    """Busca la imagen en el directorio actual, en el padre o en colab."""
    posibles = [
        nombre_archivo,
        os.path.join('..', nombre_archivo),
        os.path.join(os.path.dirname(__file__), '..', nombre_archivo),
        os.path.join('colab', nombre_archivo)
    ]
    for ruta in posibles:
        if os.path.exists(ruta):
            return os.path.abspath(ruta)
    raise FileNotFoundError(f"No se encontró la imagen: {nombre_archivo}")

def main():
    print("=" * 75)
    print("  PRÁCTICA 05.02: COMPARACIÓN DE TRES ALGORITMOS DE SEGMENTACIÓN")
    print("=" * 75)

    ruta_img = encontrar_imagen("0a85e62973f2bcf6.jpg")
    img_bgr = cv2.imread(ruta_img)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    print(f"[+] Imagen cargada: {ruta_img} ({img_rgb.shape[1]}x{img_rgb.shape[0]} px)")

    # Preprocesamiento idéntico: filtro gaussiano 5x5 (sigma=1.0)
    img_suav = cv2.GaussianBlur(img_rgb, (5, 5), sigmaX=1.0)
    print("[+] Preprocesamiento común aplicado: Filtro Gaussiano 5x5 (sigma=1.0)")

    # 1. Felzenszwalb & Huttenlocher
    t0 = time.perf_counter()
    seg_felz = felzenszwalb(img_suav, scale=200, sigma=0.8, min_size=100)
    t_felz = (time.perf_counter() - t0) * 1000.0
    n_felz = len(np.unique(seg_felz))

    # 2. SLIC Superpixels
    t0 = time.perf_counter()
    seg_slic = slic(img_suav, n_segments=300, compactness=20.0, sigma=1.0, start_label=0)
    t_slic = (time.perf_counter() - t0) * 1000.0
    n_slic = len(np.unique(seg_slic))

    # 3. Watershed con marcadores
    t0 = time.perf_counter()
    gray_blur = cv2.GaussianBlur(img_gray, (5, 5), 0)
    _, otsu_mask = cv2.threshold(gray_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    sure_bg = cv2.dilate(otsu_mask, kernel, iterations=3)
    dist = cv2.distanceTransform(255 - otsu_mask, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, 0.4 * dist.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    img_ws = img_bgr.copy()
    cv2.watershed(img_ws, markers)
    t_ws = (time.perf_counter() - t0) * 1000.0
    n_ws = len(np.unique(markers[markers > 0]))

    # Mostrar Cuadro 1 en consola
    print("\n" + "=" * 80)
    print("CUADRO 1: REGISTRO COMPARATIVO DE LOS TRES ALGORITMOS ELEGIDOS")
    print("=" * 80)
    print(f"{'Algoritmo':<16} | {'Parámetros / Inicialización':<32} | {'N.° Reg.':>9} | {'Tiempo (ms)':>11}")
    print("-" * 80)
    print(f"{'Felzenszwalb':<16} | {'scale=200, sigma=0.8, min=100':<32} | {n_felz:>9d} | {t_felz:>11.1f}")
    print(f"{'SLIC':<16} | {'n_seg=300, compact=20, sigma=1':<32} | {n_slic:>9d} | {t_slic:>11.1f}")
    print(f"{'Watershed':<16} | {'Marcadores Otsu + DistTransform':<32} | {n_ws:>9d} | {t_ws:>11.1f}")
    print("=" * 80)

    # Actualizar mosaico comparativo
    out_dir = os.path.join(os.path.dirname(__file__), '..', 'latex', 'img')
    os.makedirs(out_dir, exist_ok=True)
    mosaico_path = os.path.join(out_dir, 'fig16_comparativa_segmentacion.png')

    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=150)
    fig.suptitle("Práctica 05.02: Comparación de Algoritmos de Segmentación",
                 fontsize=14, fontweight='bold', y=0.98)
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title("(a) Original (Oso Negro)", fontsize=11, fontweight='bold')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(mark_boundaries(img_rgb, seg_felz, color=(1, 0, 0), mode='thick'))
    axes[0, 1].set_title(f"(b) Felzenszwalb: {n_felz} regiones ({t_felz:.1f} ms)", fontsize=11, fontweight='bold')
    axes[0, 1].axis('off')

    axes[1, 0].imshow(mark_boundaries(img_rgb, seg_slic, color=(0, 1, 0), mode='thick'))
    axes[1, 0].set_title(f"(c) SLIC Superpixels: {n_slic} regiones ({t_slic:.1f} ms)", fontsize=11, fontweight='bold')
    axes[1, 0].axis('off')

    ws_vis = img_rgb.copy()
    ws_vis[markers == -1] = [255, 0, 0]
    axes[1, 1].imshow(ws_vis)
    axes[1, 1].set_title(f"(d) Watershed Morfológico: {n_ws} regiones ({t_ws:.1f} ms)", fontsize=11, fontweight='bold')
    axes[1, 1].axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(mosaico_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"\n[OK] Mosaico de segmentación actualizado en: {mosaico_path}")

if __name__ == '__main__':
    main()
