# -*- coding: utf-8 -*-
"""
generar_figuras.py
------------------
Genera las 12 figuras académicas individuales canónicas de la Tarea 09
(Práctica 10: Búsqueda Facial MTCNN + AdaFace IR-101 y Anexo Técnico GAN)
en formato dual: PNG de alta resolución (dpi=240) y PDF vectorial ligero.

REGLA ESTRICTA DE DISEÑO:
  Cada archivo contiene ESTRICTAMENTE UNA SOLA IMAGEN O UN SOLO GRÁFICO
  (plt.subplots(figsize=...) de un único panel, fondo blanco, tipografía
  DejaVu Sans y fuentes embebidas pdf.fonttype=42).

Sincronización automática desde proceso/img/ (24 archivos = 12 PNG + 12 PDF):
  - IMG/                <- los 24 archivos (.png y .pdf)
  - proceso/latex/img/  <- únicamente los 12 archivos .pdf
  - LATEX/img/          <- únicamente los 12 archivos .pdf
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
from PIL import Image, ImageOps


BASE_DIR = Path(__file__).resolve().parents[2]
DATOS_DIR = BASE_DIR / "proceso" / "datos" / "loreto"
GALERIA_DIR = DATOS_DIR / "fotos"
MODELOS_DIR = BASE_DIR / "proceso" / "modelos"
RESULTADOS_DIR = BASE_DIR / "proceso" / "resultados"
IMG_OUT_DIR = BASE_DIR / "proceso" / "img"

DIR_IMG_ENTREGABLE = BASE_DIR / "IMG"
DIRS_LATEX_PDF = [
    BASE_DIR / "proceso" / "latex" / "img",
    BASE_DIR / "LATEX" / "img",
]

PNG_DPI = 240
MAX_RENDER_WIDTH_PX = 2048

CANONICAL_STEMS: Tuple[str, ...] = (
    "01_enrolamiento_original",
    "02_enrolamiento_crop_mtcnn",
    "03_galeria_ing01_deteccion",
    "04_galeria_ing02_deteccion",
    "05_galeria_ing03_deteccion",
    "06_galeria_ing04_deteccion",
    "07_galeria_ing05_deteccion",
    "08_tira_enrolada_y_hallazgos",
    "09_scores_por_rostro_galeria",
    "10_distribucion_scores_y_umbral",
    "11_sensibilidad_resolucion_gan",
    "12_comparativa_arquitecturas_gan",
)


def configurar_estilo_academico() -> None:
    """Configura tipografía académica limpia, grillas sutiles y PDF vectorial."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.4,
            "axes.titlesize": 11.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.6,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "legend.fontsize": 8.9,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.72,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def guardar_par(fig: plt.Figure, stem: str) -> List[Path]:
    """Guarda una figura individual en .png (dpi=240) y .pdf vectorial y la cierra."""
    IMG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = IMG_OUT_DIR / f"{stem}.png"
    pdf_path = IMG_OUT_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [png_path, pdf_path]


def cargar_rgb_para_render(path: Path, max_width: int = MAX_RENDER_WIDTH_PX) -> Tuple[np.ndarray, int, int]:
    """
    Carga una imagen respetando orientación EXIF en RGB y, si excede `max_width`,
    genera una copia reescalada LANCZOS solo para visualización ligera en PDF,
    devolviendo `(rgb_render, ancho_original, alto_original)` para mantener
    exactitud milimétrica en coordenadas de ejes y cajas delimitadoras.
    """
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
        w_orig, h_orig = img.size
        if w_orig > max_width:
            h_scaled = max(1, int(round(h_orig * (max_width / float(w_orig)))))
            img_render = img.resize((max_width, h_scaled), Image.Resampling.LANCZOS)
        else:
            img_render = img
        return np.asarray(img_render, dtype=np.uint8), w_orig, h_orig


# =============================================================================
# FIGURAS 01 Y 02: ENROLAMIENTO (ORIGINAL Y RECORTE MTCNN)
# =============================================================================


def graficar_imagen_enrolamiento(
    rgb_arr: np.ndarray,
    titulo: str,
    subtitulo: str,
    figsize: Tuple[float, float],
    stem: str,
) -> None:
    """Genera una figura individual de un único panel para una imagen RGB con ejes en píxeles."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(rgb_arr)
    ax.set_title(f"{titulo}\n{subtitulo}", pad=9, fontsize=11.0)
    ax.set_xlabel("Coordenada horizontal X (px)")
    ax.set_ylabel("Coordenada vertical Y (px)")
    ax.grid(False)
    fig.tight_layout()
    guardar_par(fig, stem)


# =============================================================================
# FIGURAS 03 A 07: DETECCIÓN EN GALERÍA (ing01.jpg .. ing05.jpg)
# =============================================================================


def graficar_deteccion_galeria(
    img_rec: Dict[str, Any],
    umbral: float,
    stem: str,
) -> None:
    """
    Renderiza una imagen de galería `ing0k.jpg` en proporción nativa W:H con un
    rectángulo rojo nítido (#DC2626) sobre el rostro encontrado de Loreto y una
    etiqueta compacta legible dentro de los límites de la imagen.
    """
    k = int(img_rec["k"])
    archivo = str(img_rec["archivo"])
    n_rostros = int(img_rec["rostros_detectados"])
    j_match = int(img_rec["j_match"])
    x1, y1, x2, y2 = [float(v) for v in img_rec["bbox_match"]]
    score_bb = float(img_rec["score_match_bb"])
    max_dist = img_rec.get("max_distractor_bb")

    img_path = GALERIA_DIR / archivo
    if not img_path.exists():
        raise FileNotFoundError(f"No se encontró imagen de galería: {img_path}")

    rgb_render, w_orig, h_orig = cargar_rgb_para_render(img_path)

    # Proporción nativa W:H para evitar bordes blancos excesivos
    aspect_wh = w_orig / float(h_orig)
    fig_w = 8.8 if aspect_wh > 1.9 else 8.2
    fig_h = round(fig_w / aspect_wh + 0.72, 2)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.imshow(rgb_render, extent=(0.0, float(w_orig), float(h_orig), 0.0), interpolation="bilinear")

    # Grosor visual proporcional al tamaño de la imagen (nítido en PNG y PDF vectorial)
    px_thickness_ref = max(4, int(w_orig / 260))
    lw_pt = float(np.clip(px_thickness_ref * 0.30, 2.3, 3.3))

    rect = Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        linewidth=lw_pt,
        edgecolor="#DC2626",
        facecolor="none",
        zorder=5,
        path_effects=[pe.withStroke(linewidth=lw_pt + 1.5, foreground="white", alpha=0.65)],
    )
    ax.add_patch(rect)

    # Posicionamiento adaptativo de la etiqueta para garantizar cero recorte en bordes
    x_center = 0.5 * (x1 + x2)
    margin_x = 0.015 * w_orig
    if x_center > 0.78 * w_orig:
        x_txt = min(w_orig - margin_x, x2)
        ha = "right"
    elif x_center < 0.22 * w_orig:
        x_txt = max(margin_x, x1)
        ha = "left"
    else:
        x_txt = x_center
        ha = "center"

    pad_y = 0.018 * h_orig
    if y1 > 0.13 * h_orig:
        y_txt = y1 - pad_y
        va = "bottom"
    else:
        y_txt = y2 + pad_y
        va = "top"

    etiqueta = f"Loreto | s = {score_bb:.4f}"
    ax.text(
        x_txt,
        y_txt,
        etiqueta,
        color="white",
        fontsize=8.8,
        fontweight="bold",
        ha=ha,
        va=va,
        zorder=6,
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor="#991B1B",
            edgecolor="#DC2626",
            linewidth=1.0,
            alpha=0.96,
        ),
    )

    if max_dist is not None:
        subtitulo = (
            f"{w_orig}×{h_orig} px | {n_rostros} rostros detectados | "
            f"j = {j_match} | Score = {score_bb:.4f} (> {umbral:.2f}) | "
            f"Máx. distractor = {float(max_dist):.4f}"
        )
    else:
        subtitulo = (
            f"{w_orig}×{h_orig} px | {n_rostros} rostro detectado (sin distractores) | "
            f"j = {j_match} | Score = {score_bb:.4f} (> {umbral:.2f})"
        )

    ax.set_title(
        f"Galería k = {k} ({archivo}) — Localización de Loreto (AdaFace IR-101)\n{subtitulo}",
        pad=8,
        fontsize=10.6,
    )
    ax.set_xlim(0.0, float(w_orig))
    ax.set_ylim(float(h_orig), 0.0)
    ax.set_xlabel("Coordenada horizontal X (px)")
    ax.set_ylabel("Coordenada vertical Y (px)")
    ax.grid(False)
    fig.tight_layout()
    guardar_par(fig, stem)


# =============================================================================
# FIGURA 08: TIRA COMPUESTA (ENROLADA + 5 HALLAZGOS)
# =============================================================================


def graficar_tira_enrolada_y_hallazgos(tira_rgb: np.ndarray, stem: str) -> None:
    """Renderiza el canvas RGB único de la Sección 8 dentro de un único eje sin bordes."""
    h_t, w_t = tira_rgb.shape[:2]
    fig_w = 11.4
    fig_h = round(fig_w * (h_t / float(w_t)) + 0.72, 2)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.imshow(tira_rgb)
    ax.axis("off")
    ax.set_title(
        "Comparación Directa: Rostro Enrolado (Izquierda) y 5 Coincidencias en Galería (Derecha)",
        pad=10,
        fontsize=11.6,
    )
    fig.tight_layout()
    guardar_par(fig, stem)


# =============================================================================
# FIGURA 09: BARRAS DE SIMILITUD PARA LOS N ROSTROS DE BB
# =============================================================================


def graficar_scores_por_rostro_galeria(
    detecciones: List[Dict[str, Any]],
    por_imagen: List[Dict[str, Any]],
    umbral: float,
    stem: str,
) -> None:
    """
    Gráfico de barras verticales de similitud coseno para los N rostros detectados
    en BB (j = 0..N-1), destacando en rojo carmesí los 5 aciertos (> 0.45),
    con separadores visuales por imagen ing01..ing05.
    """
    n = len(detecciones)
    js = np.array([int(d["j"]) for d in detecciones], dtype=np.int32)
    scores = np.array([float(d["score_bb"]) for d in detecciones], dtype=np.float64)
    matches = np.array([bool(d["match_gt_045"]) for d in detecciones], dtype=bool)

    colores = ["#DC2626" if m else "#64748B" for m in matches]
    bordes = ["#7F1D1D" if m else "#334155" for m in matches]

    fig, ax = plt.subplots(figsize=(10.4, 5.3))

    # Bandas alternas y separadores sutiles por imagen ing01..ing05
    y_min_plot = min(-0.14, float(np.min(scores)) - 0.05)
    y_max_plot = max(0.86, float(np.max(scores)) + 0.19)

    cursor = 0
    for idx_img, img_rec in enumerate(por_imagen):
        cnt = int(img_rec["rostros_detectados"])
        x_ini = cursor - 0.5
        x_fin = cursor + cnt - 0.5
        bg_color = "#F8FAFC" if idx_img % 2 == 0 else "#EFF6FF"
        ax.axvspan(x_ini, x_fin, color=bg_color, alpha=0.68, zorder=0)

        if idx_img > 0:
            ax.axvline(x_ini, color="#94A3B8", linestyle=":", linewidth=1.05, zorder=1)

        x_mid = cursor + (cnt - 1) / 2.0
        etq_img = str(img_rec["archivo"]).replace(".jpg", "")
        ax.text(
            x_mid,
            y_max_plot - 0.035,
            f"{etq_img}\n(n={cnt})",
            ha="center",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color="#334155",
            zorder=4,
        )
        cursor += cnt

    ax.axhline(0.0, color="#475569", linewidth=0.85, zorder=2)

    ax.bar(
        js,
        scores,
        width=0.72,
        color=colores,
        edgecolor=bordes,
        linewidth=0.8,
        zorder=3,
    )

    # Anotar el score exacto sobre cada barra positiva
    for j_val, sc_val, is_m in zip(js, scores, matches):
        if is_m:
            ax.text(
                float(j_val),
                sc_val + 0.017,
                f"{sc_val:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color="#991B1B",
                zorder=5,
            )

    linea_umbral = ax.axhline(
        umbral,
        color="#0F172A",
        linestyle="--",
        linewidth=1.65,
        zorder=4,
    )

    ax.set_xlim(-0.75, n - 0.25)
    ax.set_ylim(y_min_plot, y_max_plot)
    ax.set_xticks(js)
    ax.set_xticklabels([str(int(j)) for j in js], fontsize=8.1)
    for tick_lbl, is_m in zip(ax.get_xticklabels(), matches):
        if is_m:
            tick_lbl.set_color("#B91C1C")
            tick_lbl.set_fontweight("bold")

    ax.set_xlabel(f"Índice global de rostro detectado en la matriz BB (j = 0 .. {n - 1}, N = {n} rostros)")
    ax.set_ylabel("Similitud coseno AdaFace ($s_j = y_j \\cdot x$)")
    ax.set_title(
        f"Puntajes de Similitud Coseno por Rostro en Galería (N = {n}) — Flujo Directo BB",
        pad=10,
    )
    ax.grid(True, axis="y", zorder=0)

    n_pos = int(np.sum(matches))
    n_neg = n - n_pos
    leyenda_handles = [
        Patch(facecolor="#DC2626", edgecolor="#7F1D1D", label=f"Coincidencias Loreto (n = {n_pos}, s > {umbral:.2f})"),
        Patch(facecolor="#64748B", edgecolor="#334155", label=f"Distractores / no-coincidencias (n = {n_neg})"),
        linea_umbral,
    ]
    leyenda_labels = [
        f"Coincidencias Loreto (n = {n_pos}, s > {umbral:.2f})",
        f"Distractores / no-coincidencias (n = {n_neg})",
        f"Umbral de decisión ($\\theta = {umbral:.2f}$)",
    ]
    ax.legend(
        leyenda_handles,
        leyenda_labels,
        loc="upper right",
        bbox_to_anchor=(0.992, 0.875),
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        edgecolor="#CBD5E1",
        fontsize=8.6,
    )

    fig.tight_layout()
    guardar_par(fig, stem)


# =============================================================================
# FIGURA 10: DISTRIBUCIÓN DE SCORES, BANDA DE UMBRAL SEGURO Y ABLACIÓN UMEYAMA
# =============================================================================


def _offsets_deterministas(valores: np.ndarray, amplitud: float = 0.13) -> np.ndarray:
    """Genera desplazamientos verticales suaves y reproducibles para evitar solape de puntos."""
    orden = np.argsort(valores)
    offsets = np.zeros(len(valores), dtype=np.float64)
    patron = np.array([0.0, -0.55, 0.55, -0.95, 0.95, -0.28, 0.28, -0.78, 0.78])
    for pos, idx in enumerate(orden):
        offsets[idx] = patron[pos % len(patron)] * amplitud
    return offsets


def graficar_distribucion_scores_y_umbral(
    scores_bb: np.ndarray,
    scores_aln: np.ndarray,
    matched_indices: np.ndarray,
    eval_matching: Dict[str, Any],
    umbral: float,
    stem: str,
) -> None:
    """
    Gráfico individual (1 único eje) comparando la separación de puntajes entre
    el flujo directo BB y la ablación con alineamiento Umeyama de 5 puntos,
    mostrando los 27 impostores, los 5 genuinos, la banda de umbral seguro
    [max(S_I), min(S_G)] y el salto de margen (0.3340 -> 0.5742).
    """
    n = len(scores_bb)
    mascara_gen = np.zeros(n, dtype=bool)
    mascara_gen[matched_indices] = True

    bb_gen = scores_bb[mascara_gen]
    bb_imp = scores_bb[~mascara_gen]
    aln_gen = scores_aln[mascara_gen]
    aln_imp = scores_aln[~mascara_gen]

    st_bb = eval_matching["flujo_bb_directo"]
    st_aln = eval_matching["ablacion_umeyama_5pts"]

    fig, ax = plt.subplots(figsize=(9.4, 5.4))

    pistas = [
        {
            "y": 0.0,
            "imp": bb_imp,
            "gen": bb_gen,
            "stats": st_bb,
            "band_face": "#10B981",
            "band_edge": "#047857",
            "texto_margen": (
                f"Margen seguro Δ = {float(st_bb['margen_separacion']):.4f}  "
                f"(d' = {float(st_bb['d_prime']):.2f})"
            ),
        },
        {
            "y": 1.0,
            "imp": aln_imp,
            "gen": aln_gen,
            "stats": st_aln,
            "band_face": "#2563EB",
            "band_edge": "#1D4ED8",
            "texto_margen": (
                f"Margen seguro Δ = {float(st_aln['margen_separacion']):.4f}  "
                f"(+{float(st_aln['ganancia_margen']):.4f} | d' = {float(st_aln['d_prime']):.2f})"
            ),
        },
    ]

    # Separador horizontal sutil entre las dos pistas
    ax.axhline(0.52, color="#E2E8F0", linewidth=1.1, linestyle="-", zorder=0)

    for pista in pistas:
        y0 = float(pista["y"])
        imp = pista["imp"]
        gen = pista["gen"]
        imp_max = float(np.max(imp))
        gen_min = float(np.min(gen))
        imp_mean = float(np.mean(imp))
        gen_mean = float(np.mean(gen))

        # Banda sombreada de umbral seguro [max(S_I), min(S_G)]
        banda = Rectangle(
            (imp_max, y0 - 0.23),
            gen_min - imp_max,
            0.46,
            facecolor=pista["band_face"],
            edgecolor=pista["band_edge"],
            alpha=0.18,
            linewidth=1.1,
            linestyle="--",
            zorder=1,
        )
        ax.add_patch(banda)
        ax.plot(
            [imp_max, imp_max],
            [y0 - 0.23, y0 + 0.23],
            color=pista["band_edge"],
            linestyle=":",
            linewidth=1.15,
            zorder=2,
        )
        ax.plot(
            [gen_min, gen_min],
            [y0 - 0.23, y0 + 0.23],
            color=pista["band_edge"],
            linestyle=":",
            linewidth=1.15,
            zorder=2,
        )

        # Segmentos de rango mín–máx y diamantes de media para cada clase
        ax.plot([float(np.min(imp)), imp_max], [y0, y0], color="#475569", linewidth=1.6, alpha=0.55, zorder=2)
        ax.plot([gen_min, float(np.max(gen))], [y0, y0], color="#DC2626", linewidth=1.8, alpha=0.6, zorder=2)

        # Puntos individuales con dispersión vertical determinista
        dy_imp = _offsets_deterministas(imp, amplitud=0.13)
        dy_gen = _offsets_deterministas(gen, amplitud=0.10)

        ax.scatter(
            imp,
            y0 + dy_imp,
            s=34,
            color="#64748B",
            edgecolor="white",
            linewidth=0.55,
            alpha=0.85,
            zorder=4,
        )
        ax.scatter(
            gen,
            y0 + dy_gen,
            s=58,
            color="#DC2626",
            edgecolor="#7F1D1D",
            linewidth=0.85,
            alpha=0.95,
            zorder=5,
        )

        # Diamantes de media de impostores y genuinos
        ax.scatter(
            [imp_mean, gen_mean],
            [y0, y0],
            marker="D",
            s=66,
            color=["#1E293B", "#991B1B"],
            edgecolor="white",
            linewidth=1.0,
            zorder=6,
        )

        # Flecha de margen seguro y etiqueta sin colisiones sobre la pista
        y_arrow = y0 + 0.285
        ax.annotate(
            "",
            xy=(gen_min, y_arrow),
            xytext=(imp_max, y_arrow),
            arrowprops=dict(arrowstyle="<->", color=pista["band_edge"], lw=1.45),
            zorder=5,
        )
        ax.text(
            0.5 * (imp_max + gen_min),
            y_arrow + 0.042,
            pista["texto_margen"],
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=pista["band_edge"],
            zorder=6,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
        )

        # Extremos exactos de la zona libre de error debajo de la banda
        ax.text(
            imp_max,
            y0 - 0.265,
            f"máx I = {imp_max:.4f}",
            ha="center",
            va="top",
            fontsize=7.9,
            color="#334155",
        )
        ax.text(
            gen_min,
            y0 - 0.265,
            f"mín G = {gen_min:.4f}",
            ha="center",
            va="top",
            fontsize=7.9,
            color="#991B1B",
        )

    # Línea vertical del umbral operativo de referencia
    ax.axvline(umbral, color="#0F172A", linestyle="--", linewidth=1.75, zorder=3)

    ax.set_xlim(-0.16, 0.84)
    ax.set_ylim(-0.46, 1.94)
    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(
        [
            "Flujo directo BB\n(MTCNN 112×112)",
            "Ablación Umeyama\n(alineamiento 5 pts)",
        ],
        fontweight="bold",
    )
    ax.set_xlabel("Similitud coseno AdaFace ($s_j = y_j \\cdot x$)")
    ax.set_title(
        "Separación de Puntajes Genuinos (n = 5) vs. Impostores (n = 27) y Banda de Umbral Seguro",
        pad=10,
    )
    ax.grid(True, axis="x", zorder=0)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#64748B", markersize=7, label=f"Impostores (n = {len(bb_imp)})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#DC2626", markeredgecolor="#7F1D1D", markersize=8, label=f"Genuinos Loreto (n = {len(bb_gen)})"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#1E293B", markersize=7, label="Media de clase ($\\mu_I$, $\\mu_G$)"),
        Line2D([0], [0], color="#0F172A", linestyle="--", linewidth=1.75, label=f"Umbral operativo ($\\theta = {umbral:.2f}$)"),
        Patch(facecolor="#10B981", edgecolor="#047857", alpha=0.25, linestyle="--", label="Zona segura BB"),
        Patch(facecolor="#2563EB", edgecolor="#1D4ED8", alpha=0.22, linestyle="--", label="Zona segura Umeyama"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        edgecolor="#CBD5E1",
        fontsize=8.1,
        columnspacing=1.1,
        handletextpad=0.5,
    )

    fig.tight_layout()
    guardar_par(fig, stem)


# =============================================================================
# FIGURA 11: ESTRÉS DE RESOLUCIÓN (CONEXIÓN SRGAN — 112 -> 14 PX)
# =============================================================================


def graficar_sensibilidad_resolucion_gan(
    estres_res: Dict[str, Any],
    stem: str,
) -> None:
    """
    Gráfico individual de degradación de resolución (112, 56, 28 y 14 px -> bicúbico 112)
    sobre los 5 rostros encontrados de Loreto: similitud coseno media con banda mín–máx
    y puntos individuales frente a theta = 0.45, más norma de calidad ||f||_2 en eje secundario.
    """
    umbral = float(estres_res["umbral"])
    resultados = estres_res["resultados"]

    x = np.arange(len(resultados), dtype=np.float64)
    etiquetas_x = [
        f"{r['etiqueta']} px\n(÷{112 // int(r['resolucion_px'])})"
        if int(r["resolucion_px"]) < 112
        else f"{r['etiqueta']} px\n(Base)"
        for r in resultados
    ]
    s_mean = np.array([float(r["score_medio"]) for r in resultados], dtype=np.float64)
    s_min = np.array([float(r["score_min"]) for r in resultados], dtype=np.float64)
    s_max = np.array([float(r["score_max"]) for r in resultados], dtype=np.float64)
    n_mean = np.array([float(r["norma_media"]) for r in resultados], dtype=np.float64)
    matches_cnt = [int(r["matches_sobre_umbral"]) for r in resultados]
    tot_gal = [int(r["total_galeria"]) for r in resultados]

    fig, ax1 = plt.subplots(figsize=(8.9, 5.4))
    ax2 = ax1.twinx()

    # Zona de fallo bajo el umbral operativo
    ax1.axhspan(0.08, umbral, color="#FEE2E2", alpha=0.25, zorder=0)

    # Banda min-max de los 5 rostros de Loreto
    banda = ax1.fill_between(
        x,
        s_min,
        s_max,
        color="#3B82F6",
        alpha=0.17,
        zorder=2,
        label="Rango mín.–máx. (5 rostros)",
    )

    # Puntos individuales por imagen de galería en cada resolución
    jitter = np.linspace(-0.08, 0.08, 5)
    pts_handle = None
    for idx_r, r in enumerate(resultados):
        scores_img = [float(p["score"]) for p in r["por_imagen"]]
        sc_obj = ax1.scatter(
            x[idx_r] + jitter[: len(scores_img)],
            scores_img,
            s=30,
            color="#2563EB",
            edgecolor="white",
            linewidth=0.5,
            alpha=0.65,
            zorder=3,
        )
        if pts_handle is None:
            pts_handle = sc_obj

    # Curva principal de similitud media AdaFace
    (linea_score,) = ax1.plot(
        x,
        s_mean,
        color="#1D4ED8",
        linewidth=2.5,
        marker="o",
        markersize=7.8,
        markeredgecolor="white",
        markeredgewidth=1.0,
        zorder=5,
        label="Score coseno medio AdaFace",
    )

    # Línea de umbral operativo theta = 0.45
    linea_th = ax1.axhline(
        umbral,
        color="#DC2626",
        linestyle="--",
        linewidth=1.8,
        zorder=4,
        label=f"Umbral operativo ($\\theta = {umbral:.2f}$)",
    )

    # Curva secundaria de norma de calidad ||f||_2 (ubicada en banda superior libre)
    (linea_norma,) = ax2.plot(
        x,
        n_mean,
        color="#0F766E",
        linestyle="-.",
        linewidth=2.0,
        marker="s",
        markersize=6.6,
        markerfacecolor="#14B8A6",
        markeredgecolor="#0F766E",
        zorder=4,
        label="Norma de calidad media $\\|f\\|_2$",
    )

    # Anotaciones de score medio y tasa de aciertos sin solapamiento
    for idx_r in range(len(resultados)):
        if s_max[idx_r] < umbral:
            y_lbl = s_min[idx_r] - 0.025
            va_lbl = "top"
        else:
            y_lbl = s_max[idx_r] + 0.022
            va_lbl = "bottom"
        ax1.text(
            x[idx_r],
            y_lbl,
            f"{s_mean[idx_r]:.4f}\n({matches_cnt[idx_r]}/{tot_gal[idx_r]} > {umbral:.2f})",
            ha="center",
            va=va_lbl,
            fontsize=8.2,
            fontweight="bold",
            color="#1E3A8A" if matches_cnt[idx_r] > 0 else "#991B1B",
            zorder=6,
        )
        ax2.text(
            x[idx_r],
            n_mean[idx_r] + 0.45,
            f"{n_mean[idx_r]:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#0F766E",
            zorder=6,
        )

    ax1.set_xlim(-0.42, len(resultados) - 0.58)
    ax1.set_ylim(0.08, 0.94)
    # Rango secundario calibrado para que ||f||_2 (~24.0) quede sobre score_max sin choques
    ax2.set_ylim(8.5, 26.6)

    ax1.set_xticks(x)
    ax1.set_xticklabels(etiquetas_x, fontweight="bold")
    ax1.set_xlabel("Resolución de degradación previa al reescalado bicúbico a 112×112 px")
    ax1.set_ylabel("Similitud coseno AdaFace ($s_j = y_j \\cdot x$)", color="#1D4ED8", fontweight="bold")
    ax2.set_ylabel("Norma de calidad AdaFace $\\|f\\|_2$ media", color="#0F766E", fontweight="bold")
    ax1.tick_params(axis="y", colors="#1D4ED8")
    ax2.tick_params(axis="y", colors="#0F766E")
    ax1.grid(True, zorder=0)
    ax2.grid(False)

    ax1.set_title(
        "Estrés de Resolución en Galería de Loreto (112 → 14 px) — Conexión SRGAN\n"
        "Colapso de similitud coseno en 14×14 px frente a estabilidad de la norma $\\|f\\|_2$",
        pad=10,
        fontsize=11.0,
    )

    handles = [linea_score, banda, pts_handle, linea_th, linea_norma]
    labels = [
        "Score medio AdaFace (5 hallazgos)",
        "Rango mín.–máx. por resolución",
        "Puntajes individuales (ing01..ing05)",
        f"Umbral de decisión ($\\theta = {umbral:.2f}$)",
        "Norma de calidad media $\\|f\\|_2$ (eje der.)",
    ]
    ax1.legend(
        handles,
        labels,
        loc="lower left",
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        edgecolor="#CBD5E1",
        fontsize=8.3,
    )

    fig.tight_layout()
    guardar_par(fig, stem)


# =============================================================================
# FIGURA 12: COMPARATIVA DE PARÁMETROS DE ARQUITECTURAS GAN Y ADAFACE
# =============================================================================


def graficar_comparativa_arquitecturas_gan(
    anexo_gan: Dict[str, Any],
    stem: str,
) -> None:
    """
    Gráfico individual de barras horizontales comparando la complejidad paramétrica
    (en millones de parámetros) de los componentes verificados en PyTorch:
    DCGAN (G, D), f-AnoGAN (G, D, E) y AdaFace IR-101.
    """
    items = anexo_gan["comparativa_parametros"]
    etiquetas = [str(it["modelo"]) for it in items]
    familias = [str(it["familia"]) for it in items]
    params_abs = [int(it["parametros"]) for it in items]
    params_m = [p / 1e6 for p in params_abs]

    paleta_familia = {
        "DCGAN": ("#0284C7", "#0369A1"),
        "f-AnoGAN": ("#D97706", "#92400E"),
        "AdaFace": ("#1E3A8A", "#0F172A"),
    }
    colores_face = [paleta_familia.get(f, ("#475569", "#1E293B"))[0] for f in familias]
    colores_edge = [paleta_familia.get(f, ("#475569", "#1E293B"))[1] for f in familias]

    y_pos = np.arange(len(items), dtype=np.float64)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))

    ax.barh(
        y_pos,
        params_m,
        height=0.60,
        color=colores_face,
        edgecolor=colores_edge,
        linewidth=0.95,
        zorder=3,
    )

    # Divisores sutiles entre familias arquitecturales
    for i in range(1, len(familias)):
        if familias[i] != familias[i - 1]:
            ax.axhline(i - 0.5, color="#CBD5E1", linestyle=":", linewidth=1.1, zorder=1)

    max_m = max(params_m)
    x_lim_sup = max(84.0, max_m * 1.30)

    for yi, val_m, val_abs in zip(y_pos, params_m, params_abs):
        ax.text(
            val_m + max_m * 0.015,
            yi,
            f"{val_m:.2f} M  ({val_abs:,})",
            ha="left",
            va="center",
            fontsize=8.7,
            fontweight="bold",
            color="#0F172A",
            zorder=5,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(etiquetas, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0.0, x_lim_sup)
    ax.set_xlabel("Parámetros entrenables verificados en PyTorch (millones)")
    ax.set_title(
        "Comparativa de Complejidad Paramétrica: DCGAN, f-AnoGAN (Unidad III) y AdaFace IR-101",
        pad=10,
    )
    ax.grid(True, axis="x", zorder=0)

    tot_dcgan = int(anexo_gan["dcgan"]["params_total"]) / 1e6
    tot_fano = int(anexo_gan["fanogan"]["params_total"]) / 1e6
    tot_ada = next((p for f, p in zip(familias, params_m) if f == "AdaFace"), max_m)

    leyenda_items = [
        Patch(facecolor="#0284C7", edgecolor="#0369A1", label=f"DCGAN — Total G+D: {tot_dcgan:.2f} M"),
        Patch(facecolor="#D97706", edgecolor="#92400E", label=f"f-AnoGAN (WGAN-GP) — Total G+D+E: {tot_fano:.2f} M"),
        Patch(facecolor="#1E3A8A", edgecolor="#0F172A", label=f"AdaFace IR-101 (SearchFace): {tot_ada:.2f} M"),
    ]
    ax.legend(
        handles=leyenda_items,
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        edgecolor="#CBD5E1",
        fontsize=8.6,
    )

    fig.tight_layout()
    guardar_par(fig, stem)


# =============================================================================
# SINCRONIZACIÓN DE CARPETAS DE IMÁGENES
# =============================================================================


def sincronizar_carpetas_imagenes() -> Tuple[int, int]:
    """
    Verifica la existencia exacta de las 12 figuras canónicas en `proceso/img/`
    (12 .png + 12 .pdf = 24 archivos) y sincroniza:
      - `IMG/`: copia los 24 archivos (.png y .pdf).
      - `proceso/latex/img/` y `LATEX/img/`: copia únicamente los 12 .pdf
        (eliminando duplicados .png canónicos si existieran).
    """
    pngs: List[Path] = []
    pdfs: List[Path] = []
    for stem in CANONICAL_STEMS:
        p_png = IMG_OUT_DIR / f"{stem}.png"
        p_pdf = IMG_OUT_DIR / f"{stem}.pdf"
        if not p_png.exists() or not p_pdf.exists():
            raise FileNotFoundError(
                f"Falta archivo canónico para '{stem}' en {IMG_OUT_DIR}."
            )
        pngs.append(p_png)
        pdfs.append(p_pdf)

    todos = sorted(pngs + pdfs)
    assert len(todos) == 24, f"Se esperaban 24 archivos canónicos, hallados {len(todos)}"

    # 1) Copiar los 24 archivos (.png + .pdf) a IMG/
    DIR_IMG_ENTREGABLE.mkdir(parents=True, exist_ok=True)
    for src in todos:
        shutil.copy2(src, DIR_IMG_ENTREGABLE / src.name)

    # 2) Copiar únicamente los 12 .pdf a proceso/latex/img/ y LATEX/img/
    for latex_dir in DIRS_LATEX_PDF:
        latex_dir.mkdir(parents=True, exist_ok=True)
        for stem in CANONICAL_STEMS:
            stale_png = latex_dir / f"{stem}.png"
            if stale_png.exists():
                stale_png.unlink()
        for src_pdf in pdfs:
            shutil.copy2(src_pdf, latex_dir / src_pdf.name)

    return len(todos), len(pdfs)


# =============================================================================
# ORQUESTACIÓN PRINCIPAL
# =============================================================================


def main() -> None:
    t0 = time.perf_counter()
    configurar_estilo_academico()

    metricas_path = RESULTADOS_DIR / "metricas.json"
    npz_path = MODELOS_DIR / "searchface_artefactos.npz"

    for req in (metricas_path, npz_path):
        if not req.exists():
            raise FileNotFoundError(
                f"Falta insumo requerido: {req}. Ejecute primero ejecutar_experimentos.py."
            )

    metricas = json.loads(metricas_path.read_text(encoding="utf-8"))
    artefactos = np.load(npz_path)

    umbral = float(metricas["galeria"]["umbral_matching"])

    # -------------------------------------------------------------------------
    # FIGURAS 01 Y 02: ENROLAMIENTO
    # -------------------------------------------------------------------------
    print("[1/5] Generando figuras 01..02 de enrolamiento (loreto.jpg y recorte MTCNN)...")
    enrol = metricas["enrolamiento"]
    w_orig, h_orig = enrol["dimensiones_original_wh"]
    cw, ch = enrol["crop_dimensiones_wh"]

    graficar_imagen_enrolamiento(
        rgb_arr=artefactos["enrol_rgb"],
        titulo="Imagen de Enrolamiento Original: Loreto",
        subtitulo=(
            f"Archivo {enrol['archivo']} ({w_orig}×{h_orig} px, RGB | "
            f"{enrol['rostros_detectados']} rostro detectado)"
        ),
        figsize=(5.4, 5.9),
        stem="01_enrolamiento_original",
    )

    graficar_imagen_enrolamiento(
        rgb_arr=artefactos["enrol_crop_rgb"],
        titulo="Rostro Enrolado Recortado por MTCNN (Referencia X)",
        subtitulo=(
            f"Recorte {cw}×{ch} px | p(MTCNN) = {float(enrol['prob_mtcnn']):.4f} | "
            f"Norma AdaFace $\\|f\\|_2$ = {float(enrol['adaface_norm_bb']):.2f}"
        ),
        figsize=(4.9, 6.2),
        stem="02_enrolamiento_crop_mtcnn",
    )

    # -------------------------------------------------------------------------
    # FIGURAS 03 A 07: DETECCIÓN EN GALERÍA (ing01.jpg .. ing05.jpg)
    # -------------------------------------------------------------------------
    print("[2/5] Generando figuras 03..07 de detección facial en galería (ing01..ing05)...")
    por_imagen = sorted(metricas["galeria"]["por_imagen"], key=lambda r: int(r["k"]))
    for img_rec in por_imagen:
        k = int(img_rec["k"])
        stem = f"{k + 2:02d}_galeria_ing0{k}_deteccion"
        graficar_deteccion_galeria(img_rec=img_rec, umbral=umbral, stem=stem)

    # -------------------------------------------------------------------------
    # FIGURA 08: TIRA COMPUESTA ENROLADA + 5 HALLAZGOS
    # -------------------------------------------------------------------------
    print("[3/5] Generando figura 08 (tira compuesta: enrolada + 5 hallazgos)...")
    graficar_tira_enrolada_y_hallazgos(
        tira_rgb=artefactos["tira_compuesta_rgb"],
        stem="08_tira_enrolada_y_hallazgos",
    )

    # -------------------------------------------------------------------------
    # FIGURAS 09 A 12: MÉTRICAS DE MATCHING Y ANEXO TÉCNICO GAN
    # -------------------------------------------------------------------------
    print("[4/5] Generando figuras cuantitativas 09..12 (scores, umbral, SRGAN y parámetros GAN)...")
    graficar_scores_por_rostro_galeria(
        detecciones=metricas["galeria"]["detecciones"],
        por_imagen=por_imagen,
        umbral=umbral,
        stem="09_scores_por_rostro_galeria",
    )

    graficar_distribucion_scores_y_umbral(
        scores_bb=artefactos["scores_bb"],
        scores_aln=artefactos["scores_umeyama"],
        matched_indices=artefactos["matched_indices"],
        eval_matching=metricas["evaluacion_matching"],
        umbral=umbral,
        stem="10_distribucion_scores_y_umbral",
    )

    graficar_sensibilidad_resolucion_gan(
        estres_res=metricas["anexo_gan"]["estres_resolucion"],
        stem="11_sensibilidad_resolucion_gan",
    )

    graficar_comparativa_arquitecturas_gan(
        anexo_gan=metricas["anexo_gan"],
        stem="12_comparativa_arquitecturas_gan",
    )

    # -------------------------------------------------------------------------
    # SINCRONIZACIÓN FINAL
    # -------------------------------------------------------------------------
    print("[5/5] Sincronizando 24 archivos a IMG/ y 12 PDFs a proceso/latex/img/ y LATEX/img/...")
    n_total, n_pdfs = sincronizar_carpetas_imagenes()
    dt = time.perf_counter() - t0
    print(
        f"[OK] {n_total} archivos generados en proceso/img/ y copiados a IMG/ "
        f"({n_pdfs} PDFs sincronizados a proceso/latex/img/ y LATEX/img/) en {dt:.2f} s."
    )


if __name__ == "__main__":
    main()
