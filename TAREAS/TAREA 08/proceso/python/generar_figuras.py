# -*- coding: utf-8 -*-
"""
generar_figuras.py
------------------
Genera las 17 figuras académicas individuales de la Tarea 08 en formato dual:
PNG de alta resolución (dpi=240) y PDF vectorial ligero.

REGLA ESTRICTA DE DISEÑO:
  Cada archivo contiene ESTRICTAMENTE UNA SOLA IMAGEN O UN SOLO GRÁFICO
  (plt.subplots(figsize=...) de un único panel, sin mosaicos ni subfiguras).

Copia automáticamente los 34 archivos generados desde proceso/img/ hacia:
  - proceso/latex/img/
  - LATEX/img/
  - IMG/
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parents[2]
MODELOS_DIR = BASE_DIR / "proceso" / "modelos"
RESULTADOS_DIR = BASE_DIR / "proceso" / "resultados"
IMG_OUT_DIR = BASE_DIR / "proceso" / "img"
DESTINOS_COPIA = [
    BASE_DIR / "proceso" / "latex" / "img",
    BASE_DIR / "LATEX" / "img",
    BASE_DIR / "IMG",
]
PNG_DPI = 240


def configurar_estilo_academico() -> None:
    """Configura tipografía limpia, grillas sutiles y márgenes sin solapamiento."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.8,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.3,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def guardar_par(fig: plt.Figure, stem: str) -> List[Path]:
    """Guarda una figura individual en formato .png (dpi=240) y .pdf, y cierra la figura."""
    IMG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = IMG_OUT_DIR / f"{stem}.png"
    pdf_path = IMG_OUT_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [png_path, pdf_path]


def graficar_imagen_individual(
    rgb_arr: np.ndarray,
    titulo: str,
    subtitulo: str,
    figsize: tuple[float, float],
    stem: str,
) -> None:
    """Genera una figura con estrictamente UNA sola imagen RGB y ejes en píxeles."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(rgb_arr)
    ax.set_title(f"{titulo}\n{subtitulo}", pad=9, fontsize=11.2)
    ax.set_xlabel("Coordenada horizontal X (px)")
    ax.set_ylabel("Coordenada vertical Y (px)")
    ax.grid(False)
    fig.tight_layout()
    guardar_par(fig, stem)


def graficar_matriz_similitud(
    z_mat: np.ndarray,
    titulo: str,
    etiqueta_ejes: str,
    paso_ticks: int,
    figsize: tuple[float, float],
    stem: str,
) -> None:
    """
    Grafica un mapa de calor individual de la matriz de similitud Z = X @ X.T
    usando ax.imshow(..., interpolation='nearest') para garantizar PDFs ligeros
    y renderizado instantáneo en LaTeX incluso para matrices 3600x3600.
    """
    rocket_cmap = sns.color_palette("rocket", as_cmap=True)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(
        z_mat,
        cmap=rocket_cmap,
        vmin=-0.25,
        vmax=1.0,
        aspect="auto",
        interpolation="nearest",
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035)
    cbar.set_label("Similitud coseno (producto punto $x_i \\cdot x_j$)", fontsize=10.2)

    n = z_mat.shape[0]
    ticks = np.arange(0, n + 1, paso_ticks)
    if ticks[-1] == n:
        ticks_pos = np.append(ticks[:-1], n - 1)
    else:
        ticks_pos = ticks
    ticks_lbl = [str(int(t)) for t in ticks]
    ax.set_xticks(ticks_pos)
    ax.set_xticklabels(ticks_lbl)
    ax.set_yticks(ticks_pos)
    ax.set_yticklabels(ticks_lbl)

    ax.set_title(titulo, pad=10)
    ax.set_xlabel(etiqueta_ejes)
    ax.set_ylabel(etiqueta_ejes)
    ax.grid(False)
    fig.tight_layout()
    guardar_par(fig, stem)


def graficar_curva_roc(
    fmr: np.ndarray,
    fnmr: np.ndarray,
    stats_dict: Dict[str, Any],
    dataset_nombre: str,
    color_linea: str,
    figsize: tuple[float, float],
    stem: str,
) -> None:
    """Grafica una curva ROC individual (1 - FNMR vs. FMR) marcando AUC y EER."""
    tpr = 1.0 - fnmr
    orden = np.argsort(fmr)
    x_fmr = fmr[orden]
    y_tpr = tpr[orden]

    eer = float(stats_dict["eer"])
    auc_val = float(stats_dict["auc"])

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        linestyle="--",
        linewidth=1.3,
        color="#64748B",
        label="Clasificador aleatorio (AUC = 0.5000)",
    )
    ax.plot(
        x_fmr,
        y_tpr,
        linewidth=2.4,
        color=color_linea,
        label=f"AdaFace IR-101 ({dataset_nombre}) — AUC = {auc_val:.6f}",
    )
    ax.scatter(
        [eer],
        [1.0 - eer],
        color="#DC2626",
        s=52,
        zorder=5,
        label=f"Punto EER = {eer * 100:.3f}% (1 - FNMR = {(1.0 - eer) * 100:.3f}%)",
    )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlabel("Tasa de Falsa Aceptación — FMR (False Match Rate)")
    ax.set_ylabel("Tasa de Verdadera Aceptación — TAR = 1 − FNMR")
    ax.set_title(f"Curva ROC de Verificación Facial 1:1 — Dataset {dataset_nombre}", pad=10)
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95)
    fig.tight_layout()
    guardar_par(fig, stem)


def graficar_distribuciones(
    gscores: np.ndarray,
    iscores: np.ndarray,
    stats_dict: Dict[str, Any],
    dataset_nombre: str,
    figsize: tuple[float, float],
    stem: str,
) -> None:
    """
    Grafica un único histograma superpuesto de distribuciones de scores genuinos e impostores
    con doble escala vertical (idéntico en semántica a PyEER, con formato académico limpio).
    """
    eer_th = float(stats_dict["eer_th"])
    dprime = float(stats_dict["dprime"])
    bins = np.linspace(-0.35, 1.02, 110)

    fig, ax1 = plt.subplots(figsize=figsize)
    ax2 = ax1.twinx()

    # Impostores en ax2 y genuinos en ax1
    h_imp = ax2.hist(
        iscores,
        bins=bins,
        color="#EF4444",
        alpha=0.45,
        edgecolor="#B91C1C",
        linewidth=0.35,
        label=f"Impostores (n = {len(iscores):,}, μ = {stats_dict['imean']:.3f})",
    )
    h_gen = ax1.hist(
        gscores,
        bins=bins,
        color="#10B981",
        alpha=0.62,
        edgecolor="#047857",
        linewidth=0.4,
        label=f"Genuinos (n = {len(gscores):,}, μ = {stats_dict['gmean']:.3f})",
    )

    l_eer = ax1.axvline(
        eer_th,
        color="#1E3A8A",
        linestyle="--",
        linewidth=1.8,
        label=f"Umbral EER = {eer_th:.3f} (EER = {stats_dict['eer_pct']:.3f}%)",
    )
    l_ref = ax1.axvline(
        0.45,
        color="#7C3AED",
        linestyle=":",
        linewidth=1.7,
        label="Umbral referencia docente th = 0.45",
    )

    # Margen superior de 24% para alojar la leyenda sin tapar picos
    ax1.set_ylim(0, ax1.get_ylim()[1] * 1.26)
    ax2.set_ylim(0, ax2.get_ylim()[1] * 1.26)
    ax1.set_xlim(-0.35, 1.03)

    ax1.set_xlabel("Score de similitud coseno (AdaFace 512-D)")
    ax1.set_ylabel("Frecuencia absoluta — Pares Genuinos", color="#047857", fontweight="bold")
    ax2.set_ylabel("Frecuencia absoluta — Pares Impostores", color="#B91C1C", fontweight="bold")
    ax1.tick_params(axis="y", colors="#047857")
    ax2.tick_params(axis="y", colors="#B91C1C")

    ax1.set_title(
        f"Distribución de Scores Genuinos e Impostores — {dataset_nombre} ($d' = {dprime:.2f}$)",
        pad=10,
    )
    ax1.grid(True, axis="x")
    ax2.grid(False)

    handles = [h_gen[2][0], h_imp[2][0], l_eer, l_ref]
    labels = [
        f"Scores genuinos (n = {len(gscores):,}; μ = {stats_dict['gmean']:.3f} ± {stats_dict['gstd']:.3f})",
        f"Scores impostores (n = {len(iscores):,}; μ = {stats_dict['imean']:.3f} ± {stats_dict['istd']:.3f})",
        f"Umbral EER = {eer_th:.3f} (EER = {stats_dict['eer_pct']:.3f}%)",
        "Umbral operativo de referencia (th = 0.45)",
    ]
    ax1.legend(handles, labels, loc="upper right", frameon=True, facecolor="white", framealpha=0.95)

    fig.tight_layout()
    guardar_par(fig, stem)


def graficar_fmr_fnmr(
    thrs: np.ndarray,
    fmr: np.ndarray,
    fnmr: np.ndarray,
    stats_dict: Dict[str, Any],
    dataset_nombre: str,
    figsize: tuple[float, float],
    stem: str,
) -> None:
    """Grafica las curvas FMR y FNMR en función del umbral de similitud marcando el EER."""
    eer = float(stats_dict["eer"])
    eer_th = float(stats_dict["eer_th"])

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(thrs, fmr, linewidth=2.3, color="#DC2626", label=f"FMR — Falsa Aceptación ({dataset_nombre})")
    ax.plot(thrs, fnmr, linewidth=2.3, color="#2563EB", label=f"FNMR — Falso Rechazo ({dataset_nombre})")
    ax.axvline(eer_th, color="#0F172A", linestyle="--", linewidth=1.3, alpha=0.8)
    ax.scatter(
        [eer_th],
        [eer],
        color="#0F172A",
        s=55,
        zorder=6,
        label=f"Cruce EER = {eer * 100:.3f}% en th = {eer_th:.3f}",
    )

    ax.set_xlim(max(-0.30, float(np.min(thrs))), 1.01)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlabel("Umbral de decisión sobre similitud coseno (th)")
    ax.set_ylabel("Tasa de error biométrico (FMR / FNMR)")
    ax.set_title(f"Curvas de Error FMR y FNMR vs. Umbral — Dataset {dataset_nombre}", pad=10)
    ax.grid(True)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.45, 0.98),
        frameon=True,
        facecolor="white",
        framealpha=0.95,
    )
    fig.tight_layout()
    guardar_par(fig, stem)


def graficar_curva_det(
    fmr: np.ndarray,
    fnmr: np.ndarray,
    stats_dict: Dict[str, Any],
    dataset_nombre: str,
    color_linea: str,
    figsize: tuple[float, float],
    stem: str,
) -> None:
    """Grafica una curva DET individual (FNMR vs. FMR) marcando la bisectriz y el EER."""
    orden = np.argsort(fmr)
    x_fmr = fmr[orden]
    y_fnmr = fnmr[orden]
    eer = float(stats_dict["eer"])

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        linestyle=":",
        linewidth=1.3,
        color="#64748B",
        label="Bisectriz de equidad (FNMR = FMR)",
    )
    ax.plot(
        x_fmr,
        y_fnmr,
        linewidth=2.4,
        color=color_linea,
        label=f"Curva DET AdaFace IR-101 ({dataset_nombre})",
    )
    ax.scatter(
        [eer],
        [eer],
        color="#DC2626",
        s=54,
        zorder=6,
        label=f"EER = {eer * 100:.3f}% (th = {stats_dict['eer_th']:.3f})",
    )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Tasa de Falsa Aceptación — FMR")
    ax.set_ylabel("Tasa de Falso Rechazo — FNMR")
    ax.set_title(f"Curva DET (Detection Error Tradeoff) — Dataset {dataset_nombre}", pad=10)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95)
    fig.tight_layout()
    guardar_par(fig, stem)


def graficar_degradacion_condiciones(
    condiciones: List[Dict[str, Any]],
    figsize: tuple[float, float],
    stem: str,
) -> None:
    """
    Grafica un único diagrama de barras del Accuracy Rank-1 (1:N frente a galería yy=01)
    por condición en AR-LQ (Orig., B1..B5, L1..L5) con etiquetas porcentuales sobre cada barra.
    """
    etiquetas = [c["etiqueta_corta"] for c in condiciones]
    valores = [float(c["rank1_acc"]) for c in condiciones]
    resoluciones = [c["resolucion"] for c in condiciones]

    colores: List[str] = []
    for et in etiquetas:
        if et.startswith("Orig"):
            colores.append("#1D4ED8")  # Azul referencia AR original
        elif et.startswith("B"):
            colores.append("#D97706")  # Ámbar serie desenfoque B1..B5
        else:
            colores.append("#0D9488")  # Verde azulado serie baja resolución L1..L5

    x_pos = np.arange(len(etiquetas))
    fig, ax = plt.subplots(figsize=figsize)
    barras = ax.bar(
        x_pos,
        valores,
        width=0.64,
        color=colores,
        edgecolor="#1E293B",
        linewidth=0.8,
        zorder=3,
    )

    for rect, val, res, et in zip(barras, valores, resoluciones, etiquetas):
        altura = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            altura + 1.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.9,
            fontweight="bold",
            color="#0F172A",
        )
        if et.startswith("L"):
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                max(altura / 2.0, 4.0) if altura >= 14.0 else altura + 7.2,
                res,
                ha="center",
                va="center",
                fontsize=7.7,
                color="white" if altura >= 14.0 else "#334155",
                fontweight="bold",
            )

    # Leyenda limpia por grupo de condición
    from matplotlib.patches import Patch

    leyenda_items = [
        Patch(facecolor="#1D4ED8", edgecolor="#1E293B", label="Originales AR (02–26, 120×165)"),
        Patch(facecolor="#D97706", edgecolor="#1E293B", label="Desenfoque B1–B5 (120×165)"),
        Patch(facecolor="#0D9488", edgecolor="#1E293B", label="Baja resolución L1–L5 (48×66 a 5×7)"),
    ]

    ax.set_xticks(x_pos)
    ax.set_xticklabels(etiquetas, fontweight="bold")
    ax.set_ylim(0, 117)
    ax.set_ylabel("Exactitud de Identificación 1:N Rank-1 (%)")
    ax.set_xlabel("Condición de consulta en AR-LQ frente a galería frontal neutra (yy = 01, N = 100 sujetos)")
    ax.set_title("Robustez de AdaFace IR-101 ante Desenfoque y Baja Resolución — AR-LQ (1:N)", pad=10)
    ax.grid(True, axis="y", zorder=0)
    ax.legend(
        handles=leyenda_items,
        loc="upper right",
        fontsize=8.6,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
    )

    fig.tight_layout()
    guardar_par(fig, stem)


def sincronizar_carpetas_imagenes() -> int:
    """Copia los 34 archivos (.png y .pdf) de proceso/img/ hacia proceso/latex/img/, LATEX/img/ e IMG/."""
    archivos = sorted(
        [p for p in IMG_OUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".pdf"}]
    )
    assert len(archivos) == 34, f"Se esperaban exactamente 34 archivos en {IMG_OUT_DIR}, hay {len(archivos)}"

    for destino_dir in DESTINOS_COPIA:
        destino_dir.mkdir(parents=True, exist_ok=True)
        for src in archivos:
            shutil.copy2(src, destino_dir / src.name)
    return len(archivos)


def main() -> None:
    t0 = time.perf_counter()
    configurar_estilo_academico()

    metricas_path = RESULTADOS_DIR / "metricas.json"
    crops_path = MODELOS_DIR / "caso_basico_crops.npz"
    orl_npz_path = MODELOS_DIR / "embeddings_orl.npz"
    arlq_npz_path = MODELOS_DIR / "embeddings_arlq.npz"

    for req in [metricas_path, crops_path, orl_npz_path, arlq_npz_path]:
        if not req.exists():
            raise FileNotFoundError(f"Falta insumo requerido: {req}. Ejecute ejecutar_experimentos.py.")

    metricas = json.loads(metricas_path.read_text(encoding="utf-8"))
    crops_npz = np.load(crops_path)
    orl_npz = np.load(orl_npz_path)
    arlq_npz = np.load(arlq_npz_path)

    # =========================================================================
    # FIGURAS 01 A 06: CASO BÁSICO (1 IMAGEN POR ARCHIVO)
    # =========================================================================
    print("[1/4] Generando figuras individuales 01..06 del Caso Básico...")
    b_imgs = metricas["basic_example"]["imagenes"]

    graficar_imagen_individual(
        rgb_arr=crops_npz["orig_a1_rgb"],
        titulo="Imagen de Entrada A1: Meryl Streep",
        subtitulo=f"Archivo merylstreep1.png ({b_imgs['A1']['dimensiones_original_wh'][0]}×{b_imgs['A1']['dimensiones_original_wh'][1]} px, RGB)",
        figsize=(5.5, 6.6),
        stem="01_input_a1_meryl1",
    )
    graficar_imagen_individual(
        rgb_arr=crops_npz["crop_a1_rgb"],
        titulo="Rostro Recortado A1 (MTCNN)",
        subtitulo=(
            f"Recorte {b_imgs['A1']['flujo_docente']['crop_dimensiones_wh'][0]}×"
            f"{b_imgs['A1']['flujo_docente']['crop_dimensiones_wh'][1]} px | "
            f"||z|| AdaFace = {b_imgs['A1']['flujo_docente']['adaface_norm']:.2f}"
        ),
        figsize=(4.8, 5.8),
        stem="02_crop_a1_meryl1",
    )

    graficar_imagen_individual(
        rgb_arr=crops_npz["orig_a2_rgb"],
        titulo="Imagen de Entrada A2: Meryl Streep",
        subtitulo=f"Archivo merylstreep2.png ({b_imgs['A2']['dimensiones_original_wh'][0]}×{b_imgs['A2']['dimensiones_original_wh'][1]} px, RGB)",
        figsize=(5.5, 6.8),
        stem="03_input_a2_meryl2",
    )
    graficar_imagen_individual(
        rgb_arr=crops_npz["crop_a2_rgb"],
        titulo="Rostro Recortado A2 (MTCNN)",
        subtitulo=(
            f"Recorte {b_imgs['A2']['flujo_docente']['crop_dimensiones_wh'][0]}×"
            f"{b_imgs['A2']['flujo_docente']['crop_dimensiones_wh'][1]} px | "
            f"||z|| AdaFace = {b_imgs['A2']['flujo_docente']['adaface_norm']:.2f}"
        ),
        figsize=(4.8, 5.8),
        stem="04_crop_a2_meryl2",
    )

    graficar_imagen_individual(
        rgb_arr=crops_npz["orig_b1_rgb"],
        titulo="Imagen de Entrada B1: Arturo Vidal",
        subtitulo=f"Archivo arturovidal.png ({b_imgs['B1']['dimensiones_original_wh'][0]}×{b_imgs['B1']['dimensiones_original_wh'][1]} px, RGB)",
        figsize=(5.5, 6.8),
        stem="05_input_b1_arturo",
    )
    graficar_imagen_individual(
        rgb_arr=crops_npz["crop_b1_rgb"],
        titulo="Rostro Recortado B1 (MTCNN)",
        subtitulo=(
            f"Recorte {b_imgs['B1']['flujo_docente']['crop_dimensiones_wh'][0]}×"
            f"{b_imgs['B1']['flujo_docente']['crop_dimensiones_wh'][1]} px | "
            f"||z|| AdaFace = {b_imgs['B1']['flujo_docente']['adaface_norm']:.2f}"
        ),
        figsize=(4.8, 5.8),
        stem="06_crop_b1_arturo",
    )

    # =========================================================================
    # FIGURAS 07 A 11: DATASET ORL (400 IMÁGENES)
    # =========================================================================
    print("[2/4] Generando figuras biométricas individuales 07..11 de ORL...")
    stats_orl = metricas["orl"]["verificacion_1a1"]
    graficar_matriz_similitud(
        z_mat=orl_npz["Z"],
        titulo="Matriz de Similitud Coseno $Z = X X^\\top$ — Dataset ORL (400×400)",
        etiqueta_ejes="Índice de muestra facial ordenada (40 sujetos × 10 imágenes)",
        paso_ticks=50,
        figsize=(7.4, 6.2),
        stem="07_orl_matriz_similitud",
    )
    graficar_curva_roc(
        fmr=orl_npz["fmr"],
        fnmr=orl_npz["fnmr"],
        stats_dict=stats_orl,
        dataset_nombre="ORL",
        color_linea="#1D4ED8",
        figsize=(7.2, 5.2),
        stem="08_orl_curva_roc",
    )
    graficar_distribuciones(
        gscores=orl_npz["gscores"],
        iscores=orl_npz["iscores"],
        stats_dict=stats_orl,
        dataset_nombre="ORL",
        figsize=(7.6, 5.2),
        stem="09_orl_distribuciones",
    )
    graficar_fmr_fnmr(
        thrs=orl_npz["thrs"],
        fmr=orl_npz["fmr"],
        fnmr=orl_npz["fnmr"],
        stats_dict=stats_orl,
        dataset_nombre="ORL",
        figsize=(7.4, 5.2),
        stem="10_orl_fmr_fnmr",
    )
    graficar_curva_det(
        fmr=orl_npz["fmr"],
        fnmr=orl_npz["fnmr"],
        stats_dict=stats_orl,
        dataset_nombre="ORL",
        color_linea="#1D4ED8",
        figsize=(7.2, 5.2),
        stem="11_orl_curva_det",
    )

    # =========================================================================
    # FIGURAS 12 A 17: DATASET AR-LQ (3,600 IMÁGENES)
    # =========================================================================
    print("[3/4] Generando figuras biométricas individuales 12..17 de AR-LQ...")
    stats_arlq = metricas["arlq"]["verificacion_1a1"]
    x_arlq = arlq_npz["X"].astype(np.float32)
    y_arlq = arlq_npz["y"].astype(np.int32)
    z_arlq = np.dot(x_arlq, x_arlq.T)
    same_arlq = y_arlq[:, None] == y_arlq[None, :]
    gscores_arlq = z_arlq[same_arlq]
    iscores_arlq = z_arlq[~same_arlq]

    graficar_matriz_similitud(
        z_mat=z_arlq,
        titulo="Matriz de Similitud Coseno $Z = X X^\\top$ — Dataset AR-LQ (3,600×3,600)",
        etiqueta_ejes="Índice de muestra facial ordenada (100 sujetos × 36 condiciones)",
        paso_ticks=600,
        figsize=(7.4, 6.2),
        stem="12_arlq_matriz_similitud",
    )
    graficar_curva_roc(
        fmr=arlq_npz["fmr"],
        fnmr=arlq_npz["fnmr"],
        stats_dict=stats_arlq,
        dataset_nombre="AR-LQ",
        color_linea="#0F766E",
        figsize=(7.2, 5.2),
        stem="13_arlq_curva_roc",
    )
    graficar_distribuciones(
        gscores=gscores_arlq,
        iscores=iscores_arlq,
        stats_dict=stats_arlq,
        dataset_nombre="AR-LQ",
        figsize=(7.6, 5.2),
        stem="14_arlq_distribuciones",
    )
    graficar_fmr_fnmr(
        thrs=arlq_npz["thrs"],
        fmr=arlq_npz["fmr"],
        fnmr=arlq_npz["fnmr"],
        stats_dict=stats_arlq,
        dataset_nombre="AR-LQ",
        figsize=(7.4, 5.2),
        stem="15_arlq_fmr_fnmr",
    )
    graficar_curva_det(
        fmr=arlq_npz["fmr"],
        fnmr=arlq_npz["fnmr"],
        stats_dict=stats_arlq,
        dataset_nombre="AR-LQ",
        color_linea="#0F766E",
        figsize=(7.2, 5.2),
        stem="16_arlq_curva_det",
    )
    graficar_degradacion_condiciones(
        condiciones=metricas["condiciones"],
        figsize=(8.4, 5.0),
        stem="17_arlq_degradacion_condiciones",
    )

    print("[4/4] Sincronizando los 34 archivos (.png y .pdf) a proceso/latex/img/, LATEX/img/ e IMG/...")
    n_copiados = sincronizar_carpetas_imagenes()
    dt = time.perf_counter() - t0
    print(f"[OK] {n_copiados} archivos generados y replicados en 4 directorios en {dt:.2f} s.")


if __name__ == "__main__":
    main()
