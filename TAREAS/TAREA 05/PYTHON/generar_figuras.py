"""Figuras grandes en PNG y PDF vectorial a partir de las predicciones reales."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

from cnn_utils import CLASSES, ImageLoader, Letterbox, plot_results
from preparar_datos import WORK

FIG = WORK / "img"
RESULTS = WORK / "resultados"
LABELS = ["Bicicletas", "No personas", "Personas"]
COLORS = ["#2563eb", "#0d9488", "#ea580c"]


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(FIG / f"{name}.{ext}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def prediction_grid(dataset, result, indices, name, title):
    columns = 3
    rows = max(1, int(np.ceil(len(indices) / columns)))
    fig, axes = plt.subplots(rows, columns, figsize=(12, rows * 4.3), squeeze=False)
    selections = []
    for ax in axes.flat:
        ax.axis("off")
    for ax, idx in zip(axes.flat, indices):
        path, true = dataset.samples[int(idx)]
        pred = result["y_pred"][int(idx)]
        prob = max(result["probabilities"][int(idx)])
        with Image.open(path) as image:
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"Real: {LABELS[true]}\nPred.: {LABELS[pred]} ({prob:.1%})", fontsize=17,
                     color="#15803d" if pred == true else "#b91c1c")
        ax.text(0.5, -0.04, Path(path).name, transform=ax.transAxes,
                ha="center", va="top", fontsize=10)
        selections.append({"path": Path(path).name, "index": int(idx), "true": true,
                           "prediction": pred, "confidence": prob})
    if not len(indices):
        axes.flat[0].text(0.5, 0.5, "No se encontraron errores", ha="center")
    fig.suptitle(title, fontsize=19, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save(fig, name)
    return selections


def calibration(result, bins=10):
    probs = np.asarray(result["probabilities"])
    confidence = probs.max(axis=1)
    correct = np.asarray(result["y_true"]) == np.asarray(result["y_pred"])
    edges = np.linspace(0, 1, bins + 1)
    rows, ece = [], 0.0
    for i in range(bins):
        mask = ((confidence >= edges[i]) &
                ((confidence <= edges[i + 1]) if i == bins - 1 else (confidence < edges[i + 1])))
        n = int(mask.sum())
        if n:
            c, a = float(confidence[mask].mean()), float(correct[mask].mean())
            ece += n / len(confidence) * abs(a - c)
            rows.append({"lower": float(edges[i]), "upper": float(edges[i+1]),
                         "count": n, "confidence": c, "accuracy": a})
    return {"bins": bins, "ece": ece, "mean_confidence": float(confidence.mean()),
            "accuracy": float(correct.mean()), "bin_values": rows}


def generate():
    plt.rcParams.update({"font.size": 14, "axes.titlesize": 20, "axes.labelsize": 16,
                         "xtick.labelsize": 13, "ytick.labelsize": 13,
                         "axes.spines.top": False, "axes.spines.right": False})
    audit = json.loads((RESULTS / "auditoria_dataset.json").read_text(encoding="utf-8"))
    metrics = json.loads((RESULTS / "metricas.json").read_text(encoding="utf-8"))
    history = json.loads((RESULTS / "historial.json").read_text(encoding="utf-8"))
    train = ImageLoader(WORK / "datos/bikes3/train")
    test = ImageLoader(WORK / "datos/bikes3/test")
    selections = {}
    # Muestras de entrenamiento: posiciones equiespaciadas dentro de cada clase.
    fig, axes = plt.subplots(3, 4, figsize=(12, 12))
    for label, class_name in enumerate(CLASSES):
        candidates = np.where(np.asarray(train.targets) == label)[0]
        for ax, idx in zip(axes[label], candidates[np.linspace(0, len(candidates)-1, 4, dtype=int)]):
            path, _ = train.samples[int(idx)]
            with Image.open(path) as image:
                ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.set_title(LABELS[label], color=COLORS[label], fontsize=15)
            ax.set_xlabel(Path(path).name, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Bikes3: ejemplos reales del conjunto de entrenamiento", fontsize=19, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save(fig, "01_muestras_dataset")

    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(3)
    for j, split in enumerate(["train", "val", "test"]):
        values = [audit["counts"][f"{split}/{c}"] for c in CLASSES]
        bars = ax.bar(x + (j-1)*0.25, values, 0.24,
                      label={"train":"Entrenamiento", "val":"Validación", "test":"Prueba"}[split],
                      color=["#2563eb", "#0d9488", "#f59e0b"][j])
        ax.bar_label(bars, padding=4, fontsize=15)
    ax.set_xticks(x, LABELS)
    ax.set_ylabel("Número de imágenes")
    ax.set_ylim(0, 180)
    ax.set_title("Distribución balanceada por clase y partición")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    save(fig, "02_distribucion")

    fig, axes = plt.subplots(1, 3, figsize=(12, 6))
    image = Image.open(train.samples[0][0])
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original\n96 × 160; un canal", fontsize=16)
    axes[1].imshow(Letterbox(64)(image))
    axes[1].set_title("Letterbox\n64 × 64; tres canales", fontsize=16)
    # Comparación ilustrativa: no se usa para entrenar.
    axes[2].imshow(image.resize((64, 64)), cmap="gray", vmin=0, vmax=255)
    axes[2].set_title("Deformación directa\nNo utilizada", fontsize=16, color="#b91c1c")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Preprocesamiento: conservar la forma del objeto", fontsize=20, fontweight="bold")
    fig.tight_layout()
    save(fig, "03_preprocesamiento")

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.8)
    ax.axis("off")
    boxes = [
        (0.3, 4.2, "Entrada", "3 × 64 × 64", "Sin pesos"),
        (3.8, 4.2, "Conv1 + ReLU", "16 × 64 × 64", "448 parámetros"),
        (7.3, 4.2, "MaxPool 2 × 2", "16 × 32 × 32", "Sin pesos"),
        (10.8, 4.2, "Conv2 + ReLU", "32 × 32 × 32", "4 640 parámetros"),
        (10.8, 1.0, "MaxPool 2 × 2", "32 × 16 × 16", "Sin pesos"),
        (7.3, 1.0, "Flatten", "8 192", "Sin pesos"),
        (3.8, 1.0, "Linear + ReLU", "128", "1 048 704 parámetros"),
        (0.3, 1.0, "Linear / logits", "3 clases", "387 parámetros"),
    ]
    for x0, y0, name, shape, params in boxes:
        ax.add_patch(FancyBboxPatch((x0,y0), 2.8, 1.6, boxstyle="round,pad=0.08",
                                    facecolor="#eff6ff", edgecolor="#2563eb", linewidth=2))
        ax.text(x0+1.4, y0+1.15, name, ha="center", fontsize=13, fontweight="bold")
        ax.text(x0+1.4, y0+0.7, shape, ha="center", fontsize=14)
        ax.text(x0+1.4, y0+0.27, params, ha="center", fontsize=10, color="#475569")
    for start, end in [((3.1,5),(3.8,5)),((6.6,5),(7.3,5)),((10.1,5),(10.8,5)),
                       ((12.2,4.2),(12.2,2.6)),((10.8,1.8),(10.1,1.8)),
                       ((7.3,1.8),(6.6,1.8)),((3.8,1.8),(3.1,1.8))]:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle":"->", "lw":2})
    ax.set_title("SimpleCNN: 1 054 179 parámetros entrenables", pad=20)
    save(fig, "04_arquitectura")

    for figure in plot_results(history, FIG):
        plt.close(figure)

    for split, title in [("train", "Entrenamiento"), ("val", "Validación"), ("test", "Prueba")]:
        cm = np.asarray(metrics[split]["confusion_matrix"])
        percentages = cm / cm.sum(axis=1, keepdims=True) * 100
        fig, ax = plt.subplots(figsize=(9, 8))
        im = ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100)
        for row in range(3):
            for col in range(3):
                ax.text(col, row, f"{cm[row,col]}\n({percentages[row,col]:.1f} %)",
                        ha="center", va="center", fontsize=22,
                        color="white" if percentages[row,col]>55 else "#0f172a")
        ax.set_xticks(range(3), LABELS)
        ax.set_yticks(range(3), LABELS)
        ax.set_xlabel("Clase predicha", labelpad=15)
        ax.set_ylabel("Clase real", labelpad=15)
        ax.set_title(f"{title}: matriz de confusión\nExactitud = {metrics[split]['accuracy']:.2%}", pad=20)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Porcentaje por clase real")
        fig.tight_layout()
        save(fig, f"confusion_{split}")

    fig, ax = plt.subplots(figsize=(12, 7))
    report = metrics["test"]["classification_report"]
    x = np.arange(3)
    for j, (key, title) in enumerate([("precision", "Precisión"), ("recall", "Sensibilidad"), ("f1-score", "F1")]):
        values = [100 * report[c][key] for c in CLASSES]
        bars = ax.bar(x + (j-1)*0.25, values, 0.24, label=title, color=COLORS[j])
        ax.bar_label(bars, fmt="%.1f", fontsize=12, padding=4)
    ax.set_xticks(x, LABELS)
    ax.set_ylabel("Puntuación (%)")
    ax.set_ylim(0, 114)
    ax.set_title("Desempeño por clase en el conjunto de prueba")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    save(fig, "08_metricas_por_clase")

    true, pred = np.asarray(metrics["test"]["y_true"]), np.asarray(metrics["test"]["y_pred"])
    indices = []
    for label in range(3):
        candidates = np.where((true == label) & (true == pred))[0]
        indices.extend(candidates[:3].tolist())
    selections["correct"] = prediction_grid(test, metrics["test"], indices, "09_predicciones_correctas",
                                           "Prueba: primeros tres aciertos por clase (orden de archivo)")
    errors = np.where(true != pred)[0]
    confidence = np.asarray(metrics["test"]["probabilities"]).max(axis=1)
    indices = errors[np.argsort(-confidence[errors], kind="stable")][:9]
    selections["errors"] = prediction_grid(test, metrics["test"], indices, "10_errores",
                                          "Prueba: hasta nueve errores de mayor confianza")
    cal = calibration(metrics["test"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    values = cal["bin_values"]
    axes[0].plot([0, 1], [0, 1], "--", color="#64748b", label="Calibración ideal")
    axes[0].scatter([r["confidence"] for r in values], [r["accuracy"] for r in values],
                    s=[40 + r["count"] for r in values], color="#2563eb", label="Intervalos no vacíos")
    axes[0].set(xlabel="Confianza media", ylabel="Fracción correcta", xlim=(0,1.03), ylim=(0,1.03),
                title=f"Fiabilidad; ECE = {cal['ece']:.3f}")
    axes[0].legend(fontsize=10)
    axes[1].hist(confidence[true == pred], bins=np.linspace(0,1,11), alpha=0.75,
                 label="Aciertos", color="#0d9488")
    axes[1].hist(confidence[true != pred], bins=np.linspace(0,1,11), alpha=0.75,
                 label="Errores", color="#dc2626")
    axes[1].set(xlabel="Máxima probabilidad softmax", ylabel="Número de imágenes", title="Confianza de las predicciones")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    save(fig, "11_calibracion")
    (RESULTS / "calibracion.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    (RESULTS / "seleccion_figuras.json").write_text(json.dumps(selections, indent=2), encoding="utf-8")
    print("Figuras generadas en", FIG)


if __name__ == "__main__":
    generate()
