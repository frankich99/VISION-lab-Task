"""Audita y extrae únicamente imágenes del ZIP docente, sin modificarlo."""
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

from PIL import Image

ROOT = next(parent for parent in Path(__file__).resolve().parents
            if (parent / "MATERIAL-DE-DESARROLLO").is_dir())
WORK = ROOT / "proceso"


def prepare_data():
    archive = ROOT / "MATERIAL-DE-DESARROLLO" / "bikes3.zip"
    data_dir = WORK / "datos"
    results = WORK / "resultados"
    results.mkdir(parents=True, exist_ok=True)
    rows, pixels, counts, sizes, modes = [], defaultdict(list), Counter(), Counter(), Counter()
    with zipfile.ZipFile(archive) as z:
        for entry in sorted(z.infolist(), key=lambda e: e.filename):
            parts = PurePosixPath(entry.filename).parts
            if (len(parts) != 4 or parts[0] != "bikes3" or
                    parts[1] not in ["train", "val", "test"] or
                    parts[2] not in ["bikes", "noperson", "person"] or
                    PurePosixPath(parts[-1]).suffix.lower() not in [".png", ".jpg", ".jpeg"]):
                continue
            if any(p in [".", ".."] for p in parts):
                raise ValueError("Ruta insegura en el ZIP")
            raw = z.read(entry)
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
                width, height = image.size
                mode = image.mode
                rgb = image.convert("RGB")
                digest = hashlib.sha256(rgb.tobytes() + str(rgb.size).encode()).hexdigest()
            destination = data_dir.joinpath(*parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and destination.read_bytes() != raw:
                raise FileExistsError(f"No se sobrescribe una imagen distinta: {destination}")
            if not destination.exists():
                destination.write_bytes(raw)
            counts[f"{parts[1]}/{parts[2]}"] += 1
            sizes[f"{width}x{height}"] += 1
            modes[mode] += 1
            pixels[digest].append(entry.filename)
            rows.append({"path": entry.filename, "split": parts[1], "class": parts[2],
                         "width": width, "height": height, "mode": mode,
                         "sha256_file": hashlib.sha256(raw).hexdigest(), "sha256_pixels": digest})
    duplicate_groups = [names for names in pixels.values() if len(names) > 1]
    cross_split = [names for names in duplicate_groups
                   if len({PurePosixPath(n).parts[1] for n in names}) > 1]
    report = {
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "n_images": len(rows), "counts": dict(sorted(counts.items())),
        "sizes": dict(sizes), "modes": dict(modes),
        "duplicate_pixel_groups": duplicate_groups,
        "cross_split_duplicate_groups": cross_split,
        "audit_limit": "Exact pixel duplicates only; no guarantee of independent subjects/scenes.",
    }
    (results / "auditoria_dataset.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (results / "inventario_imagenes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=2))
    return data_dir / "bikes3"


if __name__ == "__main__":
    prepare_data()
