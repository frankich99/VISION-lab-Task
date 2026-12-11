#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Genera las figuras del informe LaTeX a partir de las salidas reales de las
prácticas 09.01 y 09.02. No reentrena nada: solo lee CSVs, JSON, PNG y MP4.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RAW_DIR = PROJECT_ROOT / "MATERIAL"
IMG_DIR = PROJECT_ROOT / "LATEX" / "img"
RUN1 = SCRIPT_DIR / "runs_lab09_01"
RUN2 = SCRIPT_DIR / "runs_lab09_02"
TRAIN_RUN = RUN2 / "runs" / "mask_yolov8s"
VAL_RUN = RUN2 / "runs" / "val_test"

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 220,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def ensure_dirs() -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 09.01 — figuras de inferencia preentrenada
# ---------------------------------------------------------------------------
def figure_video_frame() -> None:
    video = RUN1 / "video" / "traffic_test_pred.mp4"
    if not video.exists():
        print("[aviso] No existe el video anotado de 09.01")
        return
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total // 3))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        print("[aviso] No se pudo leer un frame del video")
        return
    out = IMG_DIR / "09_01_video_frame.jpg"
    cv2.imwrite(str(out), frame)
    print(f"[fig] {out}")


def figure_counts_901() -> None:
    path = RUN1 / "json" / "resumen.json"
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))

    # Conteo por clase en imágenes y en video.
    img_counts: dict[str, int] = {}
    for item in data.get("imagenes", []):
        for name, count in item.get("clases", {}).items():
            img_counts[name] = img_counts.get(name, 0) + count
    video_counts = (data.get("video") or {}).get("clases", {})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, counts, title in [
        (axes[0], img_counts, "Imágenes urbanas (2 imágenes)"),
        (axes[1], video_counts, "Video de tráfico (647 frames)"),
    ]:
        items = sorted(counts.items(), key=lambda kv: kv[1])
        if items:
            names, values = zip(*items)
            bars = ax.barh(names, values, color="#2a6f97")
            ax.bar_label(bars, padding=2, fontsize=8)
            ax.set_xlabel("Detecciones")
        ax.set_title(title)
    fig.suptitle("Práctica 09.01 — Detecciones con YOLOv8s preentrenado en COCO", fontweight="bold")
    fig.tight_layout()
    out = IMG_DIR / "09_01_conteo_clases.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out}")


def figure_detection_grid() -> None:
    paths = [
        RUN1 / "images" / "urbanview_pred.jpg",
        RUN1 / "images" / "street_test_pred.jpg",
    ]
    if not all(p.exists() for p in paths):
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, path in zip(axes, paths):
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(path.stem.replace("_pred", ""))
    fig.suptitle("Detección sobre imágenes externas con pesos COCO (sin entrenamiento)", fontweight="bold")
    fig.tight_layout()
    out = IMG_DIR / "09_01_detecciones_imagenes.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out}")


# ---------------------------------------------------------------------------
# 09.02 — figuras del dataset, entrenamiento y test
# ---------------------------------------------------------------------------
def figure_dataset_sample() -> None:
    image_path = RUN2 / "data" / "images" / "test" / "FM000155_04.jpg"
    if not image_path.exists():
        return
    img = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
    x1, x2, y1, y2 = 50, 206, 110, 226

    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.imshow(img)
    rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                         fill=False, edgecolor="#2ecc71", linewidth=2.5)
    ax.add_patch(rect)
    ax.text(x1, y1 - 6, "mascarilla (clase 0)", color="white", fontsize=9,
            bbox=dict(facecolor="#27ae60", edgecolor="none", pad=2))
    ax.axis("off")
    fig.tight_layout()
    out = IMG_DIR / "09_02_muestra_bbox.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out}")


def figure_label_diagram() -> None:
    image_path = RUN2 / "data" / "images" / "test" / "FM000155_04.jpg"
    if not image_path.exists():
        return
    img = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
    x1, x2, y1, y2 = 50, 206, 110, 226
    xn = (x1 + x2) / 2 / 256
    yn = (y1 + y2) / 2 / 256
    wn = (x2 - x1) / 256
    hn = (y2 - y1) / 256

    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    ax.imshow(img)
    ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                               fill=False, edgecolor="#f39c12", linewidth=2.5))
    ax.plot([128], [168], marker="+", markersize=14, color="#e74c3c", mew=2)
    ax.annotate("centro (xn, yn)", xy=(128, 168), xytext=(150, 120),
                color="white", fontsize=9,
                arrowprops=dict(arrowstyle="->", color="white"),
                bbox=dict(facecolor="#c0392b", edgecolor="none", pad=2))
    text = (f"c = 0\nxn = {xn:.3f}\nyn = {yn:.3f}\n"
            f"wn = {wn:.3f}\nhn = {hn:.3f}")
    ax.text(6, 246, text, color="white", fontsize=9, va="bottom",
            family="monospace",
            bbox=dict(facecolor="#1b2631", edgecolor="none", pad=5, alpha=0.85))
    ax.axis("off")
    fig.tight_layout()
    out = IMG_DIR / "09_02_label_normalizado.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out}")


def figure_split_counts() -> None:
    path = RUN2 / "preparacion.json"
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))["splits"]
    splits = ["train", "val", "test"]
    pos = [data[s]["positivas"] for s in splits]
    neg = [data[s]["negativas"] for s in splits]

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = range(len(splits))
    ax.bar(x, pos, label="Con mascarilla", color="#2e86c1")
    ax.bar(x, neg, bottom=pos, label="Sin mascarilla", color="#d5dbdb")
    for i, s in enumerate(splits):
        ax.text(i, pos[i] + neg[i] + 1.5, f"{pos[i] + neg[i]}", ha="center", fontsize=9)
        ax.text(i, pos[i] / 2, str(pos[i]), ha="center", va="center", color="white", fontsize=9)
        ax.text(i, pos[i] + neg[i] / 2, str(neg[i]), ha="center", va="center", fontsize=9)
    ax.set_xticks(list(x), ["Entrenamiento", "Validación", "Prueba"])
    ax.set_ylabel("Imágenes")
    ax.set_ylim(0, 145)
    ax.legend(loc="upper right")
    fig.tight_layout()
    out = IMG_DIR / "09_02_split.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out}")


def figure_training_curves() -> None:
    csv_path = TRAIN_RUN / "results.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    epochs = df["epoch"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, df["metrics/mAP50(B)"], marker="o", label="mAP@50", color="#1f618d")
    axes[0].plot(epochs, df["metrics/mAP50-95(B)"], marker="s", label="mAP@50-95", color="#d35400")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("mAP")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Evolución de la precisión media (validación)")
    axes[0].legend()

    axes[1].plot(epochs, df["train/box_loss"], marker="o", label="train box", color="#1f618d")
    axes[1].plot(epochs, df["val/box_loss"], marker="s", label="val box", color="#d35400")
    axes[1].plot(epochs, df["train/cls_loss"], marker="^", label="train cls", color="#27ae60")
    axes[1].plot(epochs, df["val/cls_loss"], marker="v", label="val cls", color="#c0392b")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Pérdida")
    axes[1].set_title("Pérdidas de caja y clasificación")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    out = IMG_DIR / "09_02_curvas_entrenamiento.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out}")


def figure_test_metrics() -> None:
    path = RUN2 / "metricas_test.json"
    if not path.exists():
        return
    m = json.loads(path.read_text(encoding="utf-8"))
    labels = ["Precisión", "Recall", "mAP@50", "mAP@50-95"]
    values = [m["precision"], m["recall"], m["mAP50"], m["mAP50_95"]]

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    bars = ax.bar(labels, values, color=["#2e86c1", "#27ae60", "#8e44ad", "#d35400"])
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Valor")
    fig.tight_layout()
    out = IMG_DIR / "09_02_metricas_test.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out}")


def copy_training_figures() -> None:
    mapping = {
        TRAIN_RUN / "results.png": "09_02_results_ultralytics.png",
        TRAIN_RUN / "confusion_matrix.png": "09_02_matriz_confusion.png",
        TRAIN_RUN / "confusion_matrix_normalized.png": "09_02_matriz_confusion_norm.png",
        TRAIN_RUN / "BoxF1_curve.png": "09_02_curva_f1.png",
        TRAIN_RUN / "train_batch0.jpg": "09_02_lote_entrenamiento.jpg",
        VAL_RUN / "BoxPR_curve.png": "09_02_curva_pr.png",
        VAL_RUN / "val_batch0_labels.jpg": "09_02_val_etiquetas.jpg",
        VAL_RUN / "val_batch0_pred.jpg": "09_02_val_prediccion.jpg",
        RUN2 / "runs" / "predict_FM000155_04" / "FM000155_04.jpg": "09_02_pred_FM000155_04.jpg",
        RUN2 / "runs" / "predict_testface" / "testface.jpg": "09_02_pred_testface.jpg",
    }
    for src, dst in mapping.items():
        if src.exists():
            shutil.copy2(src, IMG_DIR / dst)
            print(f"[fig] {IMG_DIR / dst}")


def copy_escudo() -> None:
    candidates = [
        Path.home() / ".gemini" / "antigravity-cli" / "brain" /
        "54d4e436-cc20-47c5-bba9-ff81f94721de" / "scratch" / "stage_lab09" /
        "part_4" / "lab_09" / "latex" / "figuras" / "escudo.png",
    ]
    for candidate in candidates:
        if candidate.exists():
            shutil.copy2(candidate, IMG_DIR / "escudo.png")
            print(f"[fig] {IMG_DIR / 'escudo.png'}")
            return


def main() -> None:
    ensure_dirs()
    figure_detection_grid()
    figure_video_frame()
    figure_counts_901()
    figure_dataset_sample()
    figure_label_diagram()
    figure_split_counts()
    figure_training_curves()
    figure_test_metrics()
    copy_training_figures()
    copy_escudo()
    print("Figuras listas en:", IMG_DIR)


if __name__ == "__main__":
    main()
