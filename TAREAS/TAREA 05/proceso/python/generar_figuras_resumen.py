"""Paneles legibles para el informe breve, sin entrenar ni alterar predicciones."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from cnn_utils import CLASSES, ImageLoader
from preparar_datos import WORK

FIG = WORK / "img"
LABELS = ["Bicicletas", "No personas", "Personas"]


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(FIG / f"{name}.{ext}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate():
    metrics = json.loads((WORK / "resultados/metricas.json").read_text(encoding="utf-8"))
    train = ImageLoader(WORK / "datos/bikes3/train")
    test = ImageLoader(WORK / "datos/bikes3/test")
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":15,"axes.spines.top":False,"axes.spines.right":False})
    fig, axes = plt.subplots(1,3,figsize=(11,4.6))
    for label, ax in enumerate(axes):
        idx = train.targets.index(label)
        path, _ = train.samples[idx]
        with Image.open(path) as image:
            ax.imshow(image,cmap="gray",vmin=0,vmax=255)
        ax.set_title(f"{label}: {LABELS[label]}",fontsize=20,fontweight="bold",pad=10)
        ax.axis("off")
    fig.tight_layout()
    save(fig,"12_muestras_resumen")

    fig, axes = plt.subplots(1,3,figsize=(17,5.8))
    for ax, split, title in zip(axes,["train","val","test"],["Entrenamiento","Validación","Prueba"]):
        result = metrics[split]
        cm = np.asarray(result["confusion_matrix"])
        percent = cm / cm.sum(axis=1,keepdims=True) * 100
        ax.imshow(percent,cmap="Blues",vmin=0,vmax=100)
        for row in range(3):
            for col in range(3):
                ax.text(col,row,str(cm[row,col]),ha="center",va="center",fontsize=30,
                        fontweight="bold",color="white" if percent[row,col]>55 else "#0f172a")
        ax.set_xticks(range(3),CLASSES,fontsize=18,rotation=20)
        ax.set_yticks(range(3),CLASSES,fontsize=18)
        ax.set_xlabel("Clase predicha",fontsize=20)
        ax.set_ylabel("Clase real",fontsize=20)
        ax.set_title(f"{title}\nAccuracy = {result['accuracy']:.2%}",fontsize=25,pad=15)
    fig.tight_layout(w_pad=2)
    save(fig,"13_matrices_resumen")

    result = metrics["test"]
    true, pred = np.asarray(result["y_true"]), np.asarray(result["y_pred"])
    confidence = np.asarray(result["probabilities"]).max(axis=1)
    correct, errors = [], []
    for label in range(3):
        right = np.where((true==label)&(true==pred))[0]
        wrong = np.where((true==label)&(true!=pred))[0]
        correct.append(int(right[0]))
        errors.append(int(wrong[np.argmax(confidence[wrong])]))
    fig, axes = plt.subplots(2,3,figsize=(12,9.5))
    selections = []
    for position, (ax, idx) in enumerate(zip(axes.flat,correct+errors)):
        path, label = test.samples[idx]
        with Image.open(path) as image:
            ax.imshow(image,cmap="gray",vmin=0,vmax=255)
        letter = "ABCDEF"[position]
        ax.set_title(f"{letter} · Real: {LABELS[label]}\n"
                     f"Pred.: {LABELS[pred[idx]]} ({confidence[idx]:.1%})",fontsize=16,
                     color="#15803d" if true[idx]==pred[idx] else "#b91c1c",pad=8)
        ax.text(0.5,-0.025,Path(path).name,transform=ax.transAxes,
                ha="center",va="top",fontsize=10)
        ax.axis("off")
        selections.append({"case":letter,"index":idx,"path":Path(path).name,
                           "true":int(true[idx]),"prediction":int(pred[idx]),
                           "confidence":float(confidence[idx])})
    fig.tight_layout(h_pad=2.4)
    save(fig,"14_casos_resumen")
    (WORK / "resultados/casos_informe_breve.json").write_text(
        json.dumps(selections,indent=2,ensure_ascii=False),encoding="utf-8")
    print("Tres paneles del informe breve generados desde resultados existentes.")


if __name__ == "__main__":
    generate()
