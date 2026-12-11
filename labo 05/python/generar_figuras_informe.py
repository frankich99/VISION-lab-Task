"""
UNIVERSIDAD NACIONAL DE SAN ANTONIO ABAD DEL CUSCO (UNSAAC)
Facultad de Ingeniería Eléctrica, Electrónica, Informática y Mecánica
Escuela Profesional de Ingeniería Informática y de Sistemas
Visión por Computador — Semestre 2026-II

Generador de Figuras de Alta Definición para el Informe Técnico en LaTeX
Genera figuras separadas, amplias y de máxima legibilidad en 'latex/img/'

Docente: Mg. Hans Harley Ccacyahuillca Bejar
Estudiante: Noe Franklin Choquenaira Quispe (Código: 133962)
"""

import os
import sys
import time
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.segmentation import felzenszwalb, slic, mark_boundaries
from skimage.color import label2rgb
from skimage.filters import sobel

# Rutas base
PYTHON_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(PYTHON_DIR)
LATEX_IMG_DIR = os.path.join(ROOT_DIR, 'latex', 'img')
os.makedirs(LATEX_IMG_DIR, exist_ok=True)


def generar_figuras_binarizacion():
    print("\n[1/2] Procesando Ejercicio 1: Binarización...")
    ruta_ruido = os.path.join(ROOT_DIR, 'ruido.png')
    img_bgr = cv2.imread(ruta_ruido)
    if img_bgr is None:
        raise FileNotFoundError(f"No se encontró: {ruta_ruido}")
    
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # 1. Método de Otsu
    t_otsu, bin_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    print(f"      Umbral Óptimo de Otsu: T* = {t_otsu:.0f}")

    # 2. Binarización Adaptativa Gaussiana
    C_CONST = 8
    bin_adapt_11 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, blockSize=11, C=C_CONST)
    bin_adapt_31 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, blockSize=31, C=C_CONST)

    # Figura 01: Original Amplia
    plt.figure(figsize=(12, 6.75), dpi=180)
    plt.imshow(gray, cmap='gray')
    plt.title("Imagen Original en Escala de Grises ('ruido.png' - 2388x1341 px)\n"
              "Manuscrito con gradiente de iluminación periférico y degradación del pergamino",
              fontsize=12, fontweight='bold', pad=10)
    plt.axis('off')
    plt.savefig(os.path.join(LATEX_IMG_DIR, 'fig01_original_ruido.png'), bbox_inches='tight', dpi=180)
    plt.close()

    # Figura 02: Otsu Amplia
    plt.figure(figsize=(12, 6.75), dpi=180)
    plt.imshow(bin_otsu, cmap='gray')
    plt.title(f"Binarización Global por Método de Otsu (Umbral Óptimo T* = {t_otsu:.0f})\n"
              "Se evidencia saturación negra masiva en bordes oscurecidos debido a la iluminación no uniforme",
              fontsize=12, fontweight='bold', pad=10)
    plt.axis('off')
    plt.savefig(os.path.join(LATEX_IMG_DIR, 'fig02_otsu_binarizacion.png'), bbox_inches='tight', dpi=180)
    plt.close()

    # Figura 03: Adaptativa W=11 Amplia
    plt.figure(figsize=(12, 6.75), dpi=180)
    plt.imshow(bin_adapt_11, cmap='gray')
    plt.title("Binarización Adaptativa Gaussiana (Ventana W = 11x11, C = 8)\n"
              "Excelente preservación de trazos finos; aparición de ruido punteado en fondos homogéneos",
              fontsize=12, fontweight='bold', pad=10)
    plt.axis('off')
    plt.savefig(os.path.join(LATEX_IMG_DIR, 'fig03_adaptativa_w11.png'), bbox_inches='tight', dpi=180)
    plt.close()

    # Figura 04: Adaptativa W=31 Amplia
    plt.figure(figsize=(12, 6.75), dpi=180)
    plt.imshow(bin_adapt_31, cmap='gray')
    plt.title("Binarización Adaptativa Gaussiana (Ventana W = 31x31, C = 8)\n"
              "Mayor estabilidad y robustez contra el ruido; preservación equilibrada del texto caligráfico",
              fontsize=12, fontweight='bold', pad=10)
    plt.axis('off')
    plt.savefig(os.path.join(LATEX_IMG_DIR, 'fig04_adaptativa_w31.png'), bbox_inches='tight', dpi=180)
    plt.close()

    # Figura 05: Mosaico 2x2
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), dpi=180)
    fig.suptitle("Panel Comparativo 2x2: Métodos de Binarización Global vs Local (ruido.png)",
                 fontsize=14, fontweight='bold', y=0.98)
    axes[0, 0].imshow(gray, cmap='gray')
    axes[0, 0].set_title("(a) Imagen Original (Escala de Grises)", fontsize=11, fontweight='bold')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(bin_otsu, cmap='gray')
    axes[0, 1].set_title(f"(b) Método de Otsu Global (T* = {t_otsu:.0f})", fontsize=11, fontweight='bold')
    axes[0, 1].axis('off')

    axes[1, 0].imshow(bin_adapt_11, cmap='gray')
    axes[1, 0].set_title("(c) Adaptativa Gaussiana (Ventana 11x11, C = 8)", fontsize=11, fontweight='bold')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(bin_adapt_31, cmap='gray')
    axes[1, 1].set_title("(d) Adaptativa Gaussiana (Ventana 31x31, C = 8)", fontsize=11, fontweight='bold')
    axes[1, 1].axis('off')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(LATEX_IMG_DIR, 'fig05_mosaico_binarizacion_2x2.png'), bbox_inches='tight', dpi=180)
    plt.close()

    # Figura 06: Histograma con Otsu
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5), dpi=180)
    axes[0].hist(gray.ravel(), bins=256, range=(0, 256), color='#1f77b4', alpha=0.75, density=True)
    axes[0].axvline(x=t_otsu, color='#d62728', linestyle='--', linewidth=2,
                    label=f'Umbral Otsu T* = {t_otsu:.0f}')
    axes[0].set_title("Histograma de Intensidad y Umbral de Otsu", fontsize=11, fontweight='bold')
    axes[0].set_xlabel("Nivel de Gris [0 - 255]")
    axes[0].set_ylabel("Densidad de Probabilidad")
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # Porcentaje de píxeles
    pct_otsu = [np.sum(bin_otsu == 0) / gray.size * 100, np.sum(bin_otsu == 255) / gray.size * 100]
    pct_w11 = [np.sum(bin_adapt_11 == 0) / gray.size * 100, np.sum(bin_adapt_11 == 255) / gray.size * 100]
    pct_w31 = [np.sum(bin_adapt_31 == 0) / gray.size * 100, np.sum(bin_adapt_31 == 255) / gray.size * 100]

    x = np.arange(3)
    w = 0.35
    axes[1].bar(x - w/2, [pct_otsu[0], pct_w11[0], pct_w31[0]], width=w, label='Fondo (0)', color='#333333')
    axes[1].bar(x + w/2, [pct_otsu[1], pct_w11[1], pct_w31[1]], width=w, label='Primer Plano (255)', color='#2ca02c')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(['Otsu', 'Adaptativa 11x11', 'Adaptativa 31x31'])
    axes[1].set_ylabel('Porcentaje (%)')
    axes[1].set_title("Distribución de Clases por Método de Binarización", fontsize=11, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(LATEX_IMG_DIR, 'fig06_histograma_otsu.png'), bbox_inches='tight', dpi=180)
    plt.close()

    # Figura 07: Zoom Comparativo
    h, w_img = gray.shape
    y1, y2 = int(h * 0.18), int(h * 0.45)
    x1, x2 = int(w_img * 0.03), int(w_img * 0.45)
    crop_gray = gray[y1:y2, x1:x2]
    crop_otsu = bin_otsu[y1:y2, x1:x2]
    crop_w11 = bin_adapt_11[y1:y2, x1:x2]
    crop_w31 = bin_adapt_31[y1:y2, x1:x2]

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), dpi=180)
    fig.suptitle("Detalle Ampliado (Zoom): Comparación de Fidelidad en Trazos Caligráficos",
                 fontsize=13, fontweight='bold', y=0.98)
    axes[0, 0].imshow(crop_gray, cmap='gray')
    axes[0, 0].set_title("(a) Original (Detalle en Escala de Grises)", fontsize=11, fontweight='bold')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(crop_otsu, cmap='gray')
    axes[0, 1].set_title(f"(b) Otsu (T*={t_otsu:.0f}) - Saturación en sombra", fontsize=11, fontweight='bold')
    axes[0, 1].axis('off')

    axes[1, 0].imshow(crop_w11, cmap='gray')
    axes[1, 0].set_title("(c) Adaptativa 11x11 - Trazo fino pero con salpicadura", fontsize=11, fontweight='bold')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(crop_w31, cmap='gray')
    axes[1, 1].set_title("(d) Adaptativa 31x31 - Trazo limpio y continuo", fontsize=11, fontweight='bold')
    axes[1, 1].axis('off')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(LATEX_IMG_DIR, 'fig07_zoom_letras_binarizacion.png'), bbox_inches='tight', dpi=180)
    plt.close()

    print("      [OK] Figuras de Binarizacion generadas con exito.")
    return t_otsu


def generar_figuras_segmentacion():
    print("\n[2/2] Procesando Ejercicio 2: Segmentación...")
    ruta_oso = os.path.join(ROOT_DIR, '0a85e62973f2bcf6.jpg')
    img_bgr = cv2.imread(ruta_oso)
    if img_bgr is None:
        raise FileNotFoundError(f"No se encontró: {ruta_oso}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Preprocesamiento idéntico
    img_suav = cv2.GaussianBlur(img_rgb, (5, 5), sigmaX=1.0)

    # 1. Felzenszwalb
    t0 = time.perf_counter()
    seg_felz = felzenszwalb(img_suav, scale=200, sigma=0.8, min_size=100)
    t_felz = (time.perf_counter() - t0) * 1000.0
    n_felz = len(np.unique(seg_felz))

    # 2. SLIC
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

    print(f"      Felzenszwalb: {n_felz} regiones en {t_felz:.1f} ms")
    print(f"      SLIC:         {n_slic} regiones en {t_slic:.1f} ms")
    print(f"      Watershed:    {n_ws} regiones en {t_ws:.1f} ms")

    # Figura 08: Original Oso
    plt.figure(figsize=(10, 6.6), dpi=180)
    plt.imshow(img_rgb)
    plt.title("Imagen de Prueba para Segmentación ('0a85e62973f2bcf6.jpg' - 1024x680 px)\n"
              "Oso negro en entorno boscoso con presencia de malla metálica y vegetación densa",
              fontsize=12, fontweight='bold', pad=10)
    plt.axis('off')
    plt.savefig(os.path.join(LATEX_IMG_DIR, 'fig08_original_oso.png'), bbox_inches='tight', dpi=180)
    plt.close()

    # Figura 09: Marcadores Watershed
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=180)
    axes[0].imshow(dist, cmap='jet')
    axes[0].set_title("(a) Mapa de Transformada de Distancia Euclidiana", fontsize=10, fontweight='bold')
    axes[0].axis('off')

    # Visualizar marcadores con colores
    marker_vis = np.zeros((*markers.shape, 3), dtype=np.uint8)
    marker_vis[sure_bg == 255] = [40, 120, 200]  # Fondo en azul
    marker_vis[sure_fg == 255] = [220, 50, 50]   # Primer plano en rojo
    marker_vis[unknown == 255] = [180, 180, 180] # Desconocido en gris
    axes[1].imshow(marker_vis)
    axes[1].set_title("(b) Máscaras: Fondo Seguro (Azul), Objeto Seguro (Rojo), Desconocido (Gris)",
                      fontsize=10, fontweight='bold')
    axes[1].axis('off')

    ws_border_img = img_rgb.copy()
    ws_border_img[markers == -1] = [255, 0, 0]
    axes[2].imshow(ws_border_img)
    axes[2].set_title("(c) Diques de Inundación de Watershed sobre la Imagen", fontsize=10, fontweight='bold')
    axes[2].axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(LATEX_IMG_DIR, 'fig09_marcadores_watershed.png'), bbox_inches='tight', dpi=180)
    plt.close()

    # Figura 10: Felzenszwalb Fronteras
    plt.figure(figsize=(10, 6.6), dpi=180)
    plt.imshow(mark_boundaries(img_rgb, seg_felz, color=(1, 0, 0), mode='thick'))
    plt.title(f"Segmentación de Felzenszwalb & Huttenlocher (k = 200, sigma = 0.8, min_size = 100)\n"
              f"{n_felz} regiones obtenidas en {t_felz:.1f} ms — Fronteras orgánicas e irregulares",
              fontsize=11, fontweight='bold', pad=10)
    plt.axis('off')
    plt.savefig(os.path.join(LATEX_IMG_DIR, 'fig10_felzenszwalb_fronteras.png'), bbox_inches='tight', dpi=180)
    plt.close()

    # Figura 11: Felzenszwalb Regiones Coloreadas
    plt.figure(figsize=(10, 6.6), dpi=180)
    plt.imshow(label2rgb(seg_felz, img_rgb, kind='avg', bg_label=-1))
    plt.title(f"Felzenszwalb: Mapa de Intensidad Media por Región ({n_felz} componentes)",
              fontsize=11, fontweight='bold', pad=10)
    plt.axis('off')
    plt.savefig(os.path.join(LATEX_IMG_DIR, 'fig11_felzenszwalb_regiones.png'), bbox_inches='tight', dpi=180)
    plt.close()

    # Figura 12: SLIC Fronteras
    plt.figure(figsize=(10, 6.6), dpi=180)
    plt.imshow(mark_boundaries(img_rgb, seg_slic, color=(0, 1, 0), mode='thick'))
    plt.title(f"Segmentación SLIC Superpixels (k = 300, compactness = 20.0, sigma = 1.0)\n"
              f"{n_slic} superpíxeles obtenidos en {t_slic:.1f} ms — Fronteras regulares cuasi-hexagonales",
              fontsize=11, fontweight='bold', pad=10)
    plt.axis('off')
    plt.savefig(os.path.join(LATEX_IMG_DIR, 'fig12_slic_fronteras.png'), bbox_inches='tight', dpi=180)
    plt.close()

    # Figura 13: SLIC Regiones Coloreadas
    plt.figure(figsize=(10, 6.6), dpi=180)
    plt.imshow(label2rgb(seg_slic, img_rgb, kind='avg', bg_label=-1))
    plt.title(f"SLIC: Mapa de Color Promedio en Espacio CIELAB ({n_slic} superpíxeles)",
              fontsize=11, fontweight='bold', pad=10)
    plt.axis('off')
    plt.savefig(os.path.join(LATEX_IMG_DIR, 'fig13_slic_regiones.png'), bbox_inches='tight', dpi=180)
    plt.close()

    # Figura 14: Watershed Fronteras
    plt.figure(figsize=(10, 6.6), dpi=180)
    plt.imshow(ws_border_img)
    plt.title(f"Segmentación por Watershed Morfológico (Basado en Marcadores Automáticos)\n"
              f"{n_ws} macro-regiones obtenidas en {t_ws:.1f} ms — Fronteras estrictamente cerradas",
              fontsize=11, fontweight='bold', pad=10)
    plt.axis('off')
    plt.savefig(os.path.join(LATEX_IMG_DIR, 'fig14_watershed_fronteras.png'), bbox_inches='tight', dpi=180)
    plt.close()

    # Figura 15: Watershed Regiones Coloreadas
    plt.figure(figsize=(10, 6.6), dpi=180)
    plt.imshow(label2rgb(markers, img_rgb, kind='avg', bg_label=-1))
    plt.title(f"Watershed: Mapa de Segmentación Macro ({n_ws} regiones conexas)",
              fontsize=11, fontweight='bold', pad=10)
    plt.axis('off')
    plt.savefig(os.path.join(LATEX_IMG_DIR, 'fig15_watershed_regiones.png'), bbox_inches='tight', dpi=180)
    plt.close()

    # Figura 16: Mosaico Comparativo 2x2
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=180)
    fig.suptitle("Panel Comparativo: Tres Algoritmos de Segmentación sobre la Misma Imagen",
                 fontsize=14, fontweight='bold', y=0.98)
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title("(a) Imagen Original (Oso Negro)", fontsize=11, fontweight='bold')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(mark_boundaries(img_rgb, seg_felz, color=(1, 0, 0), mode='thick'))
    axes[0, 1].set_title(f"(b) Felzenszwalb (k=200): {n_felz} regiones ({t_felz:.1f} ms)", fontsize=11, fontweight='bold')
    axes[0, 1].axis('off')

    axes[1, 0].imshow(mark_boundaries(img_rgb, seg_slic, color=(0, 1, 0), mode='thick'))
    axes[1, 0].set_title(f"(c) SLIC Superpixels (k=300): {n_slic} regiones ({t_slic:.1f} ms)", fontsize=11, fontweight='bold')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(ws_border_img)
    axes[1, 1].set_title(f"(d) Watershed Morfológico: {n_ws} regiones ({t_ws:.1f} ms)", fontsize=11, fontweight='bold')
    axes[1, 1].axis('off')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(LATEX_IMG_DIR, 'fig16_comparativa_segmentacion.png'), bbox_inches='tight', dpi=180)
    plt.close()

    # Figura 17: Métricas de Cuadro 1 en Gráficos de Barras
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=180)
    metodos = ['Felzenszwalb', 'SLIC', 'Watershed']
    regiones = [n_felz, n_slic, n_ws]
    tiempos = [t_felz, t_slic, t_ws]
    colores = ['#d62728', '#2ca02c', '#1f77b4']

    bars1 = axes[0].bar(metodos, regiones, color=colores, alpha=0.85, edgecolor='black', width=0.55)
    axes[0].set_title("N.° de Regiones Segmentadas", fontsize=11, fontweight='bold')
    axes[0].set_ylabel("Cantidad de Componentes")
    axes[0].grid(True, alpha=0.3, axis='y')
    for bar in bars1:
        yval = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2.0, yval + 10, f"{int(yval)}",
                     ha='center', va='bottom', fontweight='bold', fontsize=10)

    bars2 = axes[1].bar(metodos, tiempos, color=colores, alpha=0.85, edgecolor='black', width=0.55)
    axes[1].set_title("Tiempo de Cómputo (ms)", fontsize=11, fontweight='bold')
    axes[1].set_ylabel("Milisegundos")
    axes[1].grid(True, alpha=0.3, axis='y')
    for bar in bars2:
        yval = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2.0, yval + 20, f"{yval:.1f} ms",
                     ha='center', va='bottom', fontweight='bold', fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(LATEX_IMG_DIR, 'fig17_metricas_cuadro1.png'), bbox_inches='tight', dpi=180)
    plt.close()

    # Figura 18: Distribución de Tamaños de Región
    def calc_tamanos(etiquetas):
        _, counts = np.unique(etiquetas[etiquetas >= 0], return_counts=True)
        return counts

    tam_felz = calc_tamanos(seg_felz)
    tam_slic = calc_tamanos(seg_slic)
    tam_ws = calc_tamanos(markers[markers > 0])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), dpi=180)
    axes[0].hist(tam_felz, bins=30, color='#d62728', alpha=0.8, edgecolor='black')
    axes[0].set_title(f"Felzenszwalb (Mediana: {np.median(tam_felz):.0f} px)", fontsize=10, fontweight='bold')
    axes[0].set_xlabel("Píxeles por Región")
    axes[0].set_ylabel("Frecuencia")
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(tam_slic, bins=25, color='#2ca02c', alpha=0.8, edgecolor='black')
    axes[1].set_title(f"SLIC (Mediana: {np.median(tam_slic):.0f} px)", fontsize=10, fontweight='bold')
    axes[1].set_xlabel("Píxeles por Región")
    axes[1].grid(True, alpha=0.3)

    axes[2].hist(tam_ws, bins=10, color='#1f77b4', alpha=0.8, edgecolor='black')
    axes[2].set_title(f"Watershed (Mediana: {np.median(tam_ws):.0f} px)", fontsize=10, fontweight='bold')
    axes[2].set_xlabel("Píxeles por Región")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(LATEX_IMG_DIR, 'fig18_distribucion_tamanos.png'), bbox_inches='tight', dpi=180)
    plt.close()

    print("      [OK] Figuras de Segmentacion generadas con exito.")
    return (n_felz, t_felz), (n_slic, t_slic), (n_ws, t_ws)


def main():
    print("=" * 70)
    print("GENERADOR DE FIGURAS EN ALTA DEFINICIÓN PARA INFORME LATEX (LAB 05)")
    print("=" * 70)
    t_otsu = generar_figuras_binarizacion()
    (n_felz, t_felz), (n_slic, t_slic), (n_ws, t_ws) = generar_figuras_segmentacion()
    print("\n[OK] Todas las 18 figuras han sido generadas en 'latex/img/'.")


if __name__ == '__main__':
    main()
