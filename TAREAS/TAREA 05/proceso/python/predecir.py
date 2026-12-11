"""Inferencia sobre una imagen con exactamente el preprocesamiento entrenado."""
import argparse
import json
from pathlib import Path

from PIL import Image
import torch
from torchvision import transforms
from cnn_utils import CLASSES, Letterbox, SimpleCNN
from preparar_datos import WORK


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path,
                        default=WORK / "modelos/best_model.pt")
    args = parser.parse_args()
    model = SimpleCNN()
    model.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True))
    model.eval()
    with Image.open(args.image) as image:
        x = transforms.ToTensor()(Letterbox(64)(image)).unsqueeze(0)
    with torch.inference_mode():
        probs = model(x).softmax(1)[0].tolist()
    index = max(range(3), key=lambda k: probs[k])
    print(json.dumps({"class": CLASSES[index], "probabilities": dict(zip(CLASSES, probs))}, indent=2))


if __name__ == "__main__":
    main()
