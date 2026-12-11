#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Práctica 09.02 — Detección de mascarillas con YOLOv8
====================================================
Pipeline completo y reproducible:

    1) Carga y validación del dataset YOLOimages_eye_mouth.zip
    2) Anotaciones sintéticas de mascarilla (x1=50, x2=206, y1=110, y2=226)
    3) Generación de labels YOLO normalizados
    4) Split 125 / 14 / 59 (train / val / test)
    5) data.yaml
    6) Instalación de Ultralytics (fuera del script)
    7) Variables de entrenamiento
    8) Entrenamiento con yolov8s preentrenado
    9) Evaluación en test (mAP50, mAP50-95, P, R)
   10) Predicción de FM000155_04.jpg
   11) Curva Precision-Recall
   12) Predicción de una imagen nueva (testface.png)

Uso recomendado (10 épocas, autorizado por el docente):
    python p09_02_mask_detection.py

Para cumplir el enunciado literal (100 épocas):
    python p09_02_mask_detection.py --epochs 100

Solo preparar datos:
    python p09_02_mask_detection.py --prepare-only
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MATERIAL_DIR = PROJECT_ROOT / "MATERIAL"
DEFAULT_WORKDIR = SCRIPT_DIR / "runs_lab09_02"
ZIP_NAME = "YOLOimages_eye_mouth.zip"

# Caja fija indicada en el enunciado para todas las mascarillas.
MASK_BOX = {"x1": 50, "x2": 206, "y1": 110, "y2": 226}
IMG_SIZE = 256
N_TRAIN, N_VAL, N_TEST = 125, 14, 59
CLASS_NAMES = ["mascarilla"]


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pipeline YOLOv8 para detección de mascarillas.")
    p.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR)
    p.add_argument("--zip", type=Path, default=MATERIAL_DIR / ZIP_NAME)
    p.add_argument("--epochs", type=int, default=10,
                   help="Épocas de entrenamiento. 10 = demo rápida autorizada; 100 = enunciado.")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=IMG_SIZE)
    p.add_argument("--model", default="yolov8s.pt")
    p.add_argument("--device", default=None, help="'0' GPU, 'cpu' CPU; por defecto automático.")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weights", type=Path, default=None,
                   help="Si se indica, omite el entrenamiento y usa estos pesos.")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--skip-predict", action="store_true")
    return p.parse_args()


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def extract_dataset(zip_path: Path, raw_dir: Path) -> Path:
    """Extrae el ZIP y devuelve la carpeta que contiene las 198 imágenes."""
    if not zip_path.exists():
        raise FileNotFoundError(f"No se encontró el ZIP: {zip_path}")

    if not raw_dir.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)

    candidates = sorted(raw_dir.rglob("images"))
    candidates = [c for c in candidates if c.is_dir() and "__MACOSX" not in str(c)]
    if not candidates:
        # Caso alternativo: las imágenes están directamente en la raíz extraída.
        images = sorted(raw_dir.rglob("*.jpg"))
        if not images:
            raise RuntimeError("El ZIP no contiene imágenes .jpg")
        return images[0].parent
    return candidates[0]


def build_annotations(images_dir: Path, out_csv: Path) -> pd.DataFrame:
    """
    Crea el CSV de anotaciones SOLO para las imágenes con mascarilla.
    nn = 4, 5, 6 son las tres últimas fotos de cada persona.
    """
    image_files = sorted(p.name for p in images_dir.glob("*.jpg"))
    if len(image_files) != 198:
        raise RuntimeError(f"Se esperaban 198 imágenes y se encontraron {len(image_files)}")

    rows = []
    for fname in image_files:
        stem = Path(fname).stem                 # FM000008_04
        person_id, photo_id = stem.split("_")
        if int(photo_id) >= 4:                  # 4, 5, 6 -> con mascarilla
            rows.append({
                "File": fname,
                "x1": MASK_BOX["x1"],
                "x2": MASK_BOX["x2"],
                "y1": MASK_BOX["y1"],
                "y2": MASK_BOX["y2"],
                "c": 0,                          # única clase: mascarilla
                "persona": person_id,
                "foto": int(photo_id),
            })

    df = pd.DataFrame(rows)
    if len(df) != 99:
        raise RuntimeError(f"Se esperaban 99 anotaciones (33 personas x 3) y hay {len(df)}")
    if df["persona"].nunique() != 33:
        raise RuntimeError("El dataset no contiene exactamente 33 personas")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"[datos] CSV de anotaciones: {out_csv} ({len(df)} filas, {df['persona'].nunique()} personas)")
    return df


def yolo_line(row: pd.Series, width: int = IMG_SIZE, height: int = IMG_SIZE) -> str:
    """Convierte (x1, y1, x2, y2, c) al formato YOLO normalizado."""
    xn = (row.x1 + row.x2) / 2.0 / width
    yn = (row.y1 + row.y2) / 2.0 / height
    wn = (row.x2 - row.x1) / width
    hn = (row.y2 - row.y1) / height
    return f"{int(row.c)} {xn:.6f} {yn:.6f} {wn:.6f} {hn:.6f}"


def build_splits(images_dir: Path, df: pd.DataFrame, data_dir: Path) -> dict:
    """Copia imágenes y labels a data/images/{train,val,test} y data/labels/..."""
    for split in ("train", "val", "test"):
        (data_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (data_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    image_files = sorted(p.name for p in images_dir.glob("*.jpg"))
    splits = {
        "train": image_files[:N_TRAIN],
        "val": image_files[N_TRAIN:N_TRAIN + N_VAL],
        "test": image_files[N_TRAIN + N_VAL:],
    }
    assert len(splits["val"]) == N_VAL and len(splits["test"]) == N_TEST

    label_map = {row.File: yolo_line(row) for _, row in df.iterrows()}

    for split, files in splits.items():
        for fname in files:
            shutil.copy2(images_dir / fname, data_dir / "images" / split / fname)
            label_path = data_dir / "labels" / split / f"{Path(fname).stem}.txt"
            if fname in label_map:
                label_path.write_text(label_map[fname] + "\n", encoding="utf-8")

    info = {
        "total_imagenes": len(image_files),
        "train": {
            "imagenes": len(splits["train"]),
            "positivas": sum(f in label_map for f in splits["train"]),
            "negativas": sum(f not in label_map for f in splits["train"]),
            "primera": splits["train"][0],
            "ultima": splits["train"][-1],
        },
        "val": {
            "imagenes": len(splits["val"]),
            "positivas": sum(f in label_map for f in splits["val"]),
            "negativas": sum(f not in label_map for f in splits["val"]),
            "primera": splits["val"][0],
            "ultima": splits["val"][-1],
        },
        "test": {
            "imagenes": len(splits["test"]),
            "positivas": sum(f in label_map for f in splits["test"]),
            "negativas": sum(f not in label_map for f in splits["test"]),
            "primera": splits["test"][0],
            "ultima": splits["test"][-1],
            "contiene_FM000155_04": "FM000155_04.jpg" in splits["test"],
        },
    }
    print(f"[split] train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")
    return info


def write_yaml(data_dir: Path) -> Path:
    yaml_path = data_dir / "data.yaml"
    content = (
        f"path: {data_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: mascarilla\n"
    )
    yaml_path.write_text(content, encoding="utf-8")
    print(f"[yaml] {yaml_path}")
    return yaml_path


def prepare(args: argparse.Namespace) -> dict:
    workdir = args.workdir.resolve()
    data_dir = workdir / "data"
    raw_dir = workdir / "raw"

    # Limpia solo las carpetas derivadas para evitar labels huérfanos.
    reset_dir(data_dir)
    images_dir = extract_dataset(args.zip.resolve(), raw_dir)
    df = build_annotations(images_dir, workdir / "anotaciones_mascarilla.csv")
    split_info = build_splits(images_dir, df, data_dir)
    yaml_path = write_yaml(data_dir)

    summary = {
        "workdir": str(workdir),
        "dataset_zip": str(args.zip),
        "images_dir": str(images_dir),
        "anotaciones_csv": str(workdir / "anotaciones_mascarilla.csv"),
        "yaml": str(yaml_path),
        "caja_mascarilla": MASK_BOX,
        "splits": split_info,
    }
    with (workdir / "preparacion.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    return summary


# ---------------------------------------------------------------------------
# Entrenamiento / evaluación / predicción
# ---------------------------------------------------------------------------
def get_yolo():
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "Falta ultralytics. Instala con:\n"
            "    pip install -r PYTHON/requirements.txt"
        ) from exc
    return YOLO


def train(args: argparse.Namespace, yaml_path: Path, workdir: Path) -> Path:
    YOLO = get_yolo()
    print("=" * 72)
    print("ENTRENAMIENTO YOLOv8 — detección de mascarillas")
    print(f"Modelo base : {args.model}")
    print(f"Épocas      : {args.epochs}")
    print(f"Batch       : {args.batch}")
    print(f"Img size    : {args.imgsz}")
    print(f"Dataset     : {yaml_path}")
    print("=" * 72)

    model = YOLO(args.model)
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        project=str(workdir / "runs"),
        name="mask_yolov8s",
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        seed=args.seed,
        deterministic=True,
        cache=True,
        plots=True,
        device=args.device,
        workers=args.workers,
        verbose=True,
    )

    best = workdir / "runs" / "mask_yolov8s" / "weights" / "best.pt"
    if not best.exists():
        raise RuntimeError(f"No se generó el modelo entrenado: {best}")
    print(f"[train] Mejores pesos: {best}")
    return best


def metrics_to_dict(metrics) -> dict:
    box = metrics.box
    names = metrics.names
    per_class = {}
    try:
        for i, cls_id in enumerate(box.ap_class_index):
            name = names[int(cls_id)]
            per_class[name] = {
                "precision": round(float(box.p[i]), 4),
                "recall": round(float(box.r[i]), 4),
                "mAP50": round(float(box.ap50[i]), 4),
                "mAP50-95": round(float(box.ap[i]), 4),
            }
    except Exception:
        per_class = {}

    return {
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "clases": per_class,
    }


def evaluate(args: argparse.Namespace, weights: Path, yaml_path: Path, workdir: Path) -> dict:
    YOLO = get_yolo()
    model = YOLO(str(weights))
    print("=" * 72)
    print("EVALUACIÓN EN TEST")
    print("=" * 72)
    metrics = model.val(
        data=str(yaml_path),
        split="test",
        imgsz=args.imgsz,
        conf=0.001,
        iou=0.5,
        plots=True,
        project=str(workdir / "runs"),
        name="val_test",
        exist_ok=True,
        device=args.device,
        workers=args.workers,
        verbose=True,
    )
    summary = metrics_to_dict(metrics)
    summary["split"] = "test"
    summary["pesos"] = str(weights)
    print(f"[test] mAP50={summary['mAP50']:.4f}  mAP50-95={summary['mAP50_95']:.4f}  "
          f"P={summary['precision']:.4f}  R={summary['recall']:.4f}")

    with (workdir / "metricas_test.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    # CSV plano de métricas por clase (si existe).
    rows = []
    for name, m in summary["clases"].items():
        rows.append({"clase": name, **m})
    if rows:
        with (workdir / "metricas_test.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # Guarda la ruta de la curva PR generada por Ultralytics.
    pr_candidates = sorted((workdir / "runs").rglob("BoxPR_curve.png"), key=lambda p: p.stat().st_mtime)
    if pr_candidates:
        summary["curva_pr"] = str(pr_candidates[-1])
    return summary


def predict_source(args: argparse.Namespace, weights: Path, source: Path, workdir: Path,
                   name: str, conf: float = 0.25) -> dict:
    YOLO = get_yolo()
    if not source.exists():
        raise FileNotFoundError(f"No se encontró la imagen: {source}")
    model = YOLO(str(weights))
    results = model.predict(
        source=str(source),
        imgsz=args.imgsz,
        conf=conf,
        iou=0.5,
        save=True,
        project=str(workdir / "runs"),
        name=name,
        exist_ok=True,
        device=args.device,
        verbose=True,
    )
    result = results[0]
    save_dir = Path(result.save_dir)
    # Ultralytics puede convertir PNG a JPG; se busca el archivo realmente escrito.
    candidatos = [
        save_dir / source.name,
        save_dir / f"{source.stem}.jpg",
        save_dir / f"{source.stem}.png",
    ]
    annotated = next((p for p in candidatos if p.exists()), save_dir / source.name)
    n_det = int(len(result.boxes)) if result.boxes is not None else 0
    confs = result.boxes.conf.detach().cpu().numpy().tolist() if result.boxes is not None and len(result.boxes) else []
    print(f"[predict] {source.name}: {n_det} detecciones -> {annotated}")
    return {
        "source": str(source),
        "detecciones": n_det,
        "confianza_media": round(float(sum(confs) / len(confs)), 4) if confs else 0.0,
        "imagen_anotada": str(annotated),
        "carpeta_salida": str(save_dir),
    }


def main() -> int:
    args = parse_args()
    workdir = args.workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    prep = prepare(args)
    if args.prepare_only:
        print("Preparación completada. No se entrenó (--prepare-only).")
        return 0

    yaml_path = Path(prep["yaml"])
    if args.weights is not None:
        weights = args.weights.resolve()
        print(f"[train] Omitido. Usando pesos: {weights}")
    else:
        weights = train(args, yaml_path, workdir)

    evaluation = evaluate(args, weights, yaml_path, workdir)

    predictions = {}
    if not args.skip_predict:
        test_image = workdir / "data" / "images" / "test" / "FM000155_04.jpg"
        predictions["FM000155_04"] = predict_source(
            args, weights, test_image, workdir, "predict_FM000155_04", conf=0.25
        )
        new_image = MATERIAL_DIR / "testface.png"
        predictions["testface"] = predict_source(
            args, weights, new_image, workdir, "predict_testface", conf=0.25
        )

    summary = {
        "practica": "09.02",
        "modelo": args.model,
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "seed": args.seed,
        "pesos_entrenados": str(weights),
        "preparacion": prep,
        "evaluacion_test": evaluation,
        "predicciones": predictions,
    }
    with (workdir / "resumen_final.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print("=" * 72)
    print(f"Resumen final: {workdir / 'resumen_final.json'}")
    print("Listo.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
