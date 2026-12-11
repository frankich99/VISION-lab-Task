#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Práctica 09.01 — Detección de objetos con pesos preentrenados (sin entrenamiento)
================================================================================
Ejecuta YOLOv8s preentrenado en COCO (80 clases) sobre una o varias imágenes y
un video. No se realiza ningún ajuste fino: se usan únicamente los pesos
`yolov8s.pt` descargados por Ultralytics.

Salidas generadas en `PYTHON/runs_lab09_01/`:
    images/   imágenes anotadas
    video/    video anotado (MP4)
    csv/      detecciones por imagen y por frame
    json/     resumen cuantitativo

Uso:
    python p09_01_pretrained_inference.py
    python p09_01_pretrained_inference.py --conf 0.30 --imgsz 640
    python p09_01_pretrained_inference.py --images ..\\MATERIAL\\urbanview.jpg
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

# ---------------------------------------------------------------------------
# Rutas del proyecto
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MATERIAL_DIR = PROJECT_ROOT / "MATERIAL"
DEFAULT_OUTDIR = SCRIPT_DIR / "runs_lab09_01"

# Traducción de las clases COCO más frecuentes en escenas urbanas.
COCO_ES = {
    "person": "persona",
    "bicycle": "bicicleta",
    "car": "auto",
    "motorcycle": "motocicleta",
    "airplane": "avión",
    "bus": "bus",
    "train": "tren",
    "truck": "camión",
    "boat": "bote",
    "traffic light": "semáforo",
    "fire hydrant": "hidrante",
    "stop sign": "señal de pare",
    "parking meter": "parquímetro",
    "bench": "banca",
    "bird": "ave",
    "cat": "gato",
    "dog": "perro",
    "horse": "caballo",
    "sheep": "oveja",
    "cow": "vaca",
    "backpack": "mochila",
    "umbrella": "paraguas",
    "handbag": "bolso",
    "tie": "corbata",
    "suitcase": "maleta",
    "skateboard": "patineta",
    "suitcase": "maleta",
    "tennis racket": "raqueta de tenis",
    "bottle": "botella",
    "cup": "taza",
    "chair": "silla",
    "laptop": "laptop",
    "cell phone": "celular",
}


def es_name(name: str) -> str:
    """Devuelve el nombre de clase en español (o el original si no está mapeado)."""
    return COCO_ES.get(name, name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inferencia YOLOv8 preentrenado en COCO (sin entrenamiento)."
    )
    parser.add_argument("--weights", default="yolov8s.pt",
                        help="Pesos preentrenados (por defecto: yolov8s.pt).")
    parser.add_argument("--images", nargs="*", default=None,
                        help="Imágenes de entrada. Por defecto usa urbanview.jpg y street_test.jpg.")
    parser.add_argument("--video", default=None,
                        help="Video de entrada. Por defecto usa traffic_test.mp4.")
    parser.add_argument("--no-video", action="store_true", help="Omitir el procesamiento de video.")
    parser.add_argument("--conf", type=float, default=0.25, help="Umbral de confianza.")
    parser.add_argument("--iou", type=float, default=0.45, help="Umbral IoU para NMS.")
    parser.add_argument("--imgsz", type=int, default=640, help="Tamaño de inferencia.")
    parser.add_argument("--device", default=None,
                        help="'0' para GPU, 'cpu' para CPU. Por defecto automático.")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR,
                        help="Carpeta de salida.")
    return parser.parse_args()


def resolve_material(path_like: str) -> Path:
    """Resuelve una ruta relativa contra MATERIAL/ y valida que exista."""
    path = Path(path_like)
    if not path.is_absolute() and not path.exists():
        candidate = MATERIAL_DIR / path
        if candidate.exists():
            path = candidate
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de entrada: {path_like}")
    return path


def load_model(weights: str, device: str | None):
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "Falta ultralytics. Instala con: pip install -r PYTHON/requirements.txt"
        ) from exc

    # El dispositivo se pasa a predict(); no usar model.to("0") porque
    # Ultralytics espera índices enteros o "cuda:0", no el string "0".
    return YOLO(weights)


def predict_image(model, image_path: Path, outdir: Path, conf: float, iou: float,
                  imgsz: int, device: str | None) -> dict:
    """Predice una imagen, guarda la versión anotada y devuelve un resumen."""
    t0 = time.perf_counter()
    results = model.predict(
        source=str(image_path),
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = results[0]

    img_out_dir = outdir / "images"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    annotated = result.plot(line_width=2, font_size=10)
    out_image = img_out_dir / f"{image_path.stem}_pred.jpg"
    cv2.imwrite(str(out_image), annotated)

    rows: list[dict] = []
    boxes = result.boxes
    names = result.names
    if boxes is not None and len(boxes) > 0:
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)
        for (x1, y1, x2, y2), score, cls_id in zip(xyxy, confs, classes):
            name = names[int(cls_id)]
            rows.append({
                "imagen": image_path.name,
                "clase_id": int(cls_id),
                "clase": name,
                "clase_es": es_name(name),
                "confianza": round(float(score), 4),
                "x1": round(float(x1), 2),
                "y1": round(float(y1), 2),
                "x2": round(float(x2), 2),
                "y2": round(float(y2), 2),
                "ancho_px": round(float(x2 - x1), 2),
                "alto_px": round(float(y2 - y1), 2),
            })

    counts = Counter(row["clase_es"] for row in rows)
    summary = {
        "archivo": image_path.name,
        "ruta": str(image_path),
        "ancho": int(result.orig_shape[1]),
        "alto": int(result.orig_shape[0]),
        "detecciones": len(rows),
        "clases": dict(counts),
        "confianza_media": round(float(sum(r["confianza"] for r in rows) / len(rows)), 4) if rows else 0.0,
        "confianza_max": round(max((r["confianza"] for r in rows), default=0.0), 4),
        "tiempo_total_ms": round(elapsed_ms, 2),
        "imagen_anotada": str(out_image),
    }
    print(f"[imagen] {image_path.name}: {len(rows)} detecciones {dict(counts)}")
    return {"summary": summary, "rows": rows}


def predict_video(model, video_path: Path, outdir: Path, conf: float, iou: float,
                  imgsz: int, device: str | None) -> dict:
    """Procesa un video frame a frame, guarda el MP4 anotado y cuenta clases."""
    video_out_dir = outdir / "video"
    video_out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    out_video = video_out_dir / f"{video_path.stem}_pred.mp4"
    writer = cv2.VideoWriter(
        str(out_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"No se pudo crear el video de salida: {out_video}")

    rows: list[dict] = []
    frames_with_detections = 0
    total_detections = 0
    max_simultaneous = 0

    t0 = time.perf_counter()
    stream = model.predict(
        source=str(video_path),
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        stream=True,
        verbose=False,
    )
    for frame_idx, result in enumerate(stream):
        annotated = result.plot(line_width=2, font_size=10)
        writer.write(annotated)

        names = result.names
        boxes = result.boxes
        frame_counts: Counter = Counter()
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            classes = boxes.cls.detach().cpu().numpy().astype(int)
            for (x1, y1, x2, y2), score, cls_id in zip(xyxy, confs, classes):
                name = names[int(cls_id)]
                frame_counts[es_name(name)] += 1
                rows.append({
                    "frame": frame_idx,
                    "tiempo_s": round(frame_idx / fps, 3),
                    "clase_id": int(cls_id),
                    "clase": name,
                    "clase_es": es_name(name),
                    "confianza": round(float(score), 4),
                    "x1": round(float(x1), 2),
                    "y1": round(float(y1), 2),
                    "x2": round(float(x2), 2),
                    "y2": round(float(y2), 2),
                })
            frames_with_detections += 1
            total_detections += int(len(boxes))
            max_simultaneous = max(max_simultaneous, int(len(boxes)))

    writer.release()
    elapsed_s = time.perf_counter() - t0

    class_total = Counter(row["clase_es"] for row in rows)
    summary = {
        "archivo": video_path.name,
        "ruta": str(video_path),
        "fps": round(float(fps), 3),
        "ancho": width,
        "alto": height,
        "frames_procesados": frame_idx + 1 if "frame_idx" in locals() else 0,
        "frames_totales_declarados": total_frames,
        "frames_con_detecciones": frames_with_detections,
        "detecciones_totales": total_detections,
        "max_objetos_simultaneos": max_simultaneous,
        "clases": dict(class_total),
        "confianza_media": round(float(sum(r["confianza"] for r in rows) / len(rows)), 4) if rows else 0.0,
        "tiempo_total_s": round(elapsed_s, 2),
        "fps_procesamiento": round((frame_idx + 1) / elapsed_s, 2) if elapsed_s > 0 else 0.0,
        "video_anotado": str(out_video),
    }
    print(f"[video] {video_path.name}: {summary['frames_procesados']} frames, "
          f"{total_detections} detecciones {dict(class_total)}")
    return {"summary": summary, "rows": rows}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    outdir = args.outdir.resolve()
    (outdir / "csv").mkdir(parents=True, exist_ok=True)
    (outdir / "json").mkdir(parents=True, exist_ok=True)

    image_inputs = args.images if args.images else ["urbanview.jpg", "street_test.jpg"]
    image_paths = [resolve_material(p) for p in image_inputs]

    video_path = None
    if not args.no_video:
        video_path = resolve_material(args.video or "traffic_test.mp4")

    print("=" * 72)
    print("Práctica 09.01 — YOLOv8 preentrenado (COCO), sin entrenamiento")
    print(f"Pesos        : {args.weights}")
    print(f"Confianza    : {args.conf}")
    print(f"Img size     : {args.imgsz}")
    print(f"Salida       : {outdir}")
    print("=" * 72)

    model = load_model(args.weights, args.device)

    image_summaries = []
    image_rows: list[dict] = []
    for image_path in image_paths:
        result = predict_image(model, image_path, outdir, args.conf, args.iou,
                               args.imgsz, args.device)
        image_summaries.append(result["summary"])
        image_rows.extend(result["rows"])

    write_csv(outdir / "csv" / "detecciones_imagenes.csv", image_rows)

    video_summary = None
    if video_path is not None:
        video_result = predict_video(model, video_path, outdir, args.conf, args.iou,
                                     args.imgsz, args.device)
        video_summary = video_result["summary"]
        write_csv(outdir / "csv" / "detecciones_video.csv", video_result["rows"])

    summary = {
        "practica": "09.01",
        "modo": "pesos preentrenados COCO — sin entrenamiento",
        "pesos": args.weights,
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "imagenes": image_summaries,
        "video": video_summary,
    }
    with (outdir / "json" / "resumen.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print("-" * 72)
    print(f"Resumen guardado en: {outdir / 'json' / 'resumen.json'}")
    print("Listo.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
