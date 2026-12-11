"""Adaptación explícita de la API solicitada por CNN_Bikes3_empty.ipynb.

El material original se conserva sin cambios como cnn_utils_original.py.
Se reutilizan su clase base y sus dos funciones de curvas. Las funciones
nuevas corrigen el promedio por lote y soportan CPU/GPU sin cargar todo
el conjunto en un único lote.
"""
from pathlib import Path
import random
import time

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import torch
from torch import nn
from torchvision import datasets, transforms

from cnn_utils_original import (
    ImageClassificationBase, plot_accuracies, plot_losses,
)

CLASSES = ["bikes", "noperson", "person"]


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


class Letterbox:
    """Reduce sin deformar ni recortar; rellena con gris 128."""
    def __init__(self, size=64):
        self.size = size

    def __call__(self, image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        return ImageOps.pad(
            image, (self.size, self.size), method=Image.Resampling.BILINEAR,
            color=(128, 128, 128), centering=(0.5, 0.5),
        )


class ImageLoader(datasets.ImageFolder):
    """ImageFolder compatible con ImageLoader(path=...) de la plantilla."""
    def __init__(self, path, image_size=64, transform=None):
        if transform is None:
            transform = transforms.Compose([Letterbox(image_size), transforms.ToTensor()])
        super().__init__(str(path), transform=transform)
        if self.classes != CLASSES:
            raise ValueError(f"Clases inesperadas: {self.classes}; se esperaba {CLASSES}")


class SimpleCNN(ImageClassificationBase):
    """Arquitectura de la plantilla: dos convoluciones y dos capas densas."""
    def __init__(self, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(32 * 16 * 16, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        if x.shape[1:] != (3, 64, 64):
            raise ValueError(f"Se esperaba (N,3,64,64); recibido {tuple(x.shape)}")
        return self.classifier(torch.flatten(self.features(x), 1))


@torch.no_grad()
def evaluate_model(model, loader, set_name="Evaluación", device="cpu", verbose=True):
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, true, predicted, probabilities = 0.0, [], [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += criterion(logits, labels).item()
        true.extend(labels.cpu().tolist())
        predicted.extend(logits.argmax(1).cpu().tolist())
        probabilities.extend(logits.softmax(1).cpu().tolist())
    if not true:
        raise ValueError("No se puede evaluar un conjunto vacío")
    report = classification_report(
        true, predicted, labels=[0, 1, 2], target_names=CLASSES,
        output_dict=True, zero_division=0,
    )
    result = {
        "name": set_name, "n": len(true), "loss": total_loss / len(true),
        "accuracy": float(accuracy_score(true, predicted)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "balanced_accuracy": float(report["macro avg"]["recall"]),
        "confusion_matrix": confusion_matrix(true, predicted, labels=[0, 1, 2]).tolist(),
        "classification_report": report,
        "y_true": true, "y_pred": predicted, "probabilities": probabilities,
    }
    if verbose:
        print(f"{set_name}: n={len(true)}, accuracy={result['accuracy']:.4f}, "
              f"macro-F1={result['macro_f1']:.4f}, loss={result['loss']:.4f}")
        print(np.asarray(result["confusion_matrix"]))
    return result


def train_model(model, train_loader, val_loader, criterion, optimizer, epochs=50,
                save_path="best_model.pt", device="cpu", patience=12,
                callback=None):
    """Solo validación selecciona el checkpoint; test no entra al entrenamiento.

    train_loss y train_acc son métricas online (pesos cambian entre lotes).
    val_loss y val_acc se calculan con pesos fijos al final de cada época.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.to(device)
    history, best_acc, best_loss, best_epoch = [], -1.0, float("inf"), 0
    stale = 0
    print("Época  Train-loss  Val-loss  Train-acc  Val-acc  Mejor  Segundos", flush=True)
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Pérdida no finita")
            loss.backward()
            optimizer.step()
            total += len(labels)
            loss_sum += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
        val = evaluate_model(model, val_loader, device=device, verbose=False)
        improved = (val["accuracy"] > best_acc or
                    (val["accuracy"] == best_acc and val["loss"] < best_loss))
        if improved:
            best_acc, best_loss, best_epoch = val["accuracy"], val["loss"], epoch
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, save_path)
            stale = 0
        else:
            stale += 1
        record = {
            "epoch": epoch, "train_loss": loss_sum / total,
            "train_acc": correct / total, "val_loss": val["loss"],
            "val_acc": val["accuracy"], "best": improved,
            "seconds": time.perf_counter() - start,
        }
        history.append(record)
        print(f"{epoch:5d} {record['train_loss']:11.4f} {record['val_loss']:9.4f} "
              f"{record['train_acc']:10.4f} {record['val_acc']:8.4f} "
              f"{'*' if improved else '-':>6} {record['seconds']:8.2f}", flush=True)
        if callback is not None:
            callback(model, epoch, val)
        if stale >= patience:
            print(f"Parada temprana: {patience} épocas sin mejora.", flush=True)
            break
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
               save_path.with_name("last_model.pt"))
    print(f"Mejor época: {best_epoch}; val_acc={best_acc:.4f}; val_loss={best_loss:.4f}")
    return history


def plot_results(history, save_dir=None):
    """Reutiliza las dos funciones de curvas del archivo docente original."""
    figures = []
    for name, plotter in [("accuracy_validacion", plot_accuracies), ("perdidas", plot_losses)]:
        fig = plt.figure(figsize=(12, 7))
        plotter(history)
        # Las utilidades originales indexan desde cero: se muestran épocas 1..N.
        ax = fig.axes[0]
        curve_labels = (["Validación"] if name.startswith("accuracy")
                        else ["Entrenamiento", "Validación"])
        for line, label in zip(ax.lines, curve_labels):
            line.set_xdata(np.arange(1, len(history) + 1))
            line.set_label(label)
        ax.set_xlabel("Época")
        ax.set_ylabel("Exactitud de validación" if name.startswith("accuracy") else "Entropía cruzada")
        ax.set_title("Exactitud de validación por época" if name.startswith("accuracy")
                     else "Pérdida de entrenamiento y validación")
        best = max(history, key=lambda r: (r["val_acc"], -r["val_loss"]))
        ax.axvline(best["epoch"], color="#64748b", linestyle="--",
                   label=f"Checkpoint: época {best['epoch']}")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            for extension in ["png", "pdf"]:
                fig.savefig(Path(save_dir) / f"{name}.{extension}", dpi=220, bbox_inches="tight")
        figures.append(fig)
    return figures
