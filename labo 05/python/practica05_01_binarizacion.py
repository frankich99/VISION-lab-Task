"""
UNIVERSIDAD NACIONAL DE SAN ANTONIO ABAD DEL CUSCO (UNSAAC)
Facultad de Ingeniería Eléctrica, Electrónica, Informática y Mecánica
Escuela Profesional de Ingeniería Informática y de Sistemas
Visión por Computador — Semestre 2026-II

Práctica 05.01: Binarización de Imágenes mediante Diversos Métodos
Docente: Mg. Hans Harley Ccacyahuillca Bejar
Estudiante: Noe Franklin Choquenaira Quispe (Código: 133962)
"""

import os
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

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
    print("=" * 70)
    print("  PRÁCTICA 05.01: BINARIZACIÓN (OTSU VS ADAPTATIVA GAUSSIANA)")
    print("=" * 70)

    ruta_img = encontrar_imagen("ruido.png")
    img_bgr = cv2.imread(ruta_img)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    print(f"[+] Imagen cargada: {ruta_img}")
    print(f"[+] Dimensiones: {gray.shape[1]}x{gray.shape[0]} px | Intensidad media: {gray.mean():.2f}")

    # 1. Binarización Global mediante Otsu
    t_otsu, bin_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    px_fondo = np.sum(bin_otsu == 0)
    px_primer_plano = np.sum(bin_otsu == 255)

    print("\n--- MÉTODO DE OTSU GLOBAL ---")
    print(f"  Umbral óptimo global calculado: T* = {t_otsu:.0f}")
    print(f"  Píxeles fondo (0):         {px_fondo:>10,d} ({px_fondo / gray.size * 100:.2f}%)")
    print(f"  Píxeles primer plano (255): {px_primer_plano:>10,d} ({px_primer_plano / gray.size * 100:.2f}%)")

    # 2. Binarización Adaptativa Gaussiana
    C_CONST = 8
    bin_adapt_11 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, blockSize=11, C=C_CONST)
    bin_adapt_31 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, blockSize=31, C=C_CONST)

    print("\n--- BINARIZACIÓN ADAPTATIVA GAUSSIANA ---")
    print(f"  Ventana 11x11 (C={C_CONST}): Píxeles blancos = {np.sum(bin_adapt_11 == 255):>10,d} ({np.sum(bin_adapt_11 == 255) / gray.size * 100:.2f}%)")
    print(f"  Ventana 31x31 (C={C_CONST}): Píxeles blancos = {np.sum(bin_adapt_31 == 255):>10,d} ({np.sum(bin_adapt_31 == 255) / gray.size * 100:.2f}%)")

    # Guardar mosaico de salida
    out_dir = os.path.join(os.path.dirname(__file__), '..', 'latex', 'img')
    os.makedirs(out_dir, exist_ok=True)
    mosaico_path = os.path.join(out_dir, 'fig05_mosaico_binarizacion_2x2.png')

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=150)
    fig.suptitle("Práctica 05.01: Binarización Global vs Local (ruido.png)", fontsize=14, fontweight='bold', y=0.98)
    axes[0, 0].imshow(gray, cmap='gray')
    axes[0, 0].set_title("(a) Original en Escala de Grises", fontsize=11, fontweight='bold')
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
    plt.savefig(mosaico_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"\n[OK] Mosaico comparativo actualizado en: {mosaico_path}")

if __name__ == '__main__':
    main()
