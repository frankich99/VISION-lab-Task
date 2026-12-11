"""Experimento reproducible: entrenamiento, selección por val y evaluación final."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

from cnn_utils import ImageLoader, SimpleCNN, evaluate_model, seed_everything, train_model
from preparar_datos import ROOT, WORK, prepare_data


def save_json(path, content):
    Path(path).write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")


def run():
    config_path = WORK / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    seed_everything(config["seed"])
    torch.set_num_threads(config["cpu_threads"])
    device = config["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA solicitada pero no disponible; cambie config.json a cpu")
    data_dir = prepare_data()
    datasets = {s: ImageLoader(data_dir / s, image_size=config["image_size"])
                for s in ["train", "val", "test"]}
    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(datasets["train"], batch_size=config["batch_size"],
                              shuffle=True, generator=generator, num_workers=config["num_workers"])
    loaders = {s: DataLoader(ds, batch_size=config["batch_size"], shuffle=False,
                             num_workers=config["num_workers"]) for s, ds in datasets.items()}
    model = SimpleCNN()
    model_dir, results = WORK / "modelos", WORK / "resultados"
    model_dir.mkdir(parents=True, exist_ok=True)
    snapshots = results / "validacion_por_epoca"
    snapshots.mkdir(parents=True, exist_ok=True)
    # Muestras de validación fijas; test no se consulta en el bucle.
    fixed = np.linspace(0, len(datasets["val"]) - 1, 16, dtype=int)

    def snapshot(current_model, epoch, val):
        fig, axes = plt.subplots(4, 4, figsize=(10, 12))
        for ax, index in zip(axes.flat, fixed):
            image, label = datasets["val"][int(index)]
            pred = val["y_pred"][int(index)]
            ax.imshow(image.permute(1, 2, 0))
            ax.set_title(f"Real: {datasets['val'].classes[label]}\nPred.: {datasets['val'].classes[pred]}",
                         fontsize=9, color="#15803d" if pred == label else "#b91c1c")
            ax.axis("off")
        fig.suptitle(f"Validación — época {epoch}", fontsize=16)
        fig.tight_layout()
        fig.savefig(snapshots / f"predicciones_{epoch:03d}.png", dpi=90)
        plt.close(fig)
        save_json(snapshots / f"matriz_{epoch:03d}.json", val["confusion_matrix"])

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    started = time.perf_counter()
    history = train_model(model, train_loader, loaders["val"], criterion, optimizer,
                          epochs=config["epochs"], patience=config["patience"],
                          device=device, save_path=model_dir / "best_model.pt", callback=snapshot)
    training_seconds = time.perf_counter() - started
    save_json(results / "historial.json", history)
    with (results / "historial.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    best = max(history, key=lambda r: (r["val_acc"], -r["val_loss"]))
    model.load_state_dict(torch.load(model_dir / "best_model.pt", map_location=device, weights_only=True))
    metrics = {}
    for split in ["train", "val", "test"]:
        metrics[split] = evaluate_model(model, loaders[split], set_name=split, device=device)
        with (results / f"predicciones_{split}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "real", "predicted", "p_bikes", "p_noperson", "p_person"])
            for (path, _), true, pred, prob in zip(datasets[split].samples, metrics[split]["y_true"],
                                                   metrics[split]["y_pred"], metrics[split]["probabilities"]):
                writer.writerow([Path(path).relative_to(data_dir).as_posix(), true, pred, *prob])
    save_json(results / "metricas.json", metrics)
    metadata = {
        "utc": datetime.now(timezone.utc).isoformat(), "config": config,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (WORK / "python").glob("*.py")},
        "git_commit": None, "git_note": "La carpeta de trabajo no es un repositorio git.",
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "platform": platform.platform(),
        "device": device, "cpu_threads": torch.get_num_threads(),
        "parameters": sum(p.numel() for p in model.parameters()),
        "best_epoch": best["epoch"], "epochs_completed": len(history),
        "best_val_accuracy": best["val_acc"], "best_val_loss": best["val_loss"],
        "training_wall_seconds_including_snapshots": training_seconds,
        "training_loop_seconds": sum(r["seconds"] for r in history),
        "checkpoint_sha256": hashlib.sha256((model_dir / "best_model.pt").read_bytes()).hexdigest(),
        "test_used_for_selection": False,
    }
    save_json(results / "experimento.json", metadata)
    save_json(model_dir / "config_modelo.json", {"classes": datasets["train"].classes,
                                                "class_to_idx": datasets["train"].class_to_idx,
                                                "image_size": 64, "preprocessing": "RGB + letterbox gray128 + ToTensor"})
    (results / "arquitectura.txt").write_text(str(model), encoding="utf-8")
    print("Resultados guardados en", results)


if __name__ == "__main__":
    original = ROOT / "MATERIAL-DE-DESARROLLO" / "cnn_utils.py"
    target = WORK / "python" / "cnn_utils_original.py"
    if not target.exists():
        shutil.copy2(original, target)
    run()
