"""Organiza copias finales; no sobrescribe archivos ajenos o editados por el usuario."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

from preparar_datos import ROOT, WORK


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish():
    manifest_file = WORK / "resultados/archivos_publicados.json"
    previous = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.exists() else {}
    copies = []
    latex = WORK / "latex"
    # La entrega incluye solo fuentes y figuras utilizadas en main.tex.
    main_source = (latex / "main.tex").read_text(encoding="utf-8")
    for name in ["main.tex","main.pdf","autor.tex","datos_resultados.tex",
                 "tabla_global.tex","tabla_clases.tex"]:
        copies.append((latex / name, ROOT / "LATEX" / name))
    figure_names = set(re.findall(r"\\panel\{([^}]+)\}",main_source))
    figure_names.update(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}",main_source))
    for name in sorted(figure_names):
        if "#" not in name:
            copies.append((latex / "img" / name,ROOT / "LATEX/img" / name))
    copies.append((WORK / "colab/CNN_Bikes3_completo.ipynb", ROOT / "COLAB/CNN_Bikes3_completo.ipynb"))
    for source in (WORK / "python").glob("*.py"):
        copies.append((source, ROOT / "PYTHON" / source.name))
    for source in (WORK / "img").glob("*"):
        if source.suffix in [".pdf", ".png"]:
            copies.append((source, ROOT / "IMG" / source.name))
    copies.extend([(WORK / "requirements.txt", ROOT / "PYTHON/requirements.txt"),
                   (WORK / "requirements-entorno.txt", ROOT / "PYTHON/requirements-entorno.txt")])
    # Comprobar todo antes de empezar a copiar.
    for source, target in copies:
        if not source.exists():
            raise FileNotFoundError(source)
        key = target.relative_to(ROOT).as_posix()
        if target.exists() and digest(target) not in [digest(source), previous.get(key)]:
            raise FileExistsError(f"Se conserva el archivo del usuario: {target}")
    wanted = {target.relative_to(ROOT).as_posix() for _, target in copies}
    retired = []
    for key, old_digest in previous.items():
        path = ROOT / key
        if key.startswith("LATEX/") and key not in wanted and path.is_file():
            if digest(path) != old_digest:
                raise FileExistsError(f"Se conserva el archivo editado por el usuario: {path}")
            backup = WORK / "respaldo_informe_extenso/archivos_retirados" / key
            if backup.exists() and digest(backup) != old_digest:
                backup = backup.with_name(f"{backup.stem}_{old_digest[:8]}{backup.suffix}")
            retired.append((path,backup))
    for path, backup in retired:
        backup.parent.mkdir(parents=True,exist_ok=True)
        shutil.move(str(path),str(backup))
    manifest = {}
    for source, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        manifest[target.relative_to(ROOT).as_posix()] = digest(target)
    manifest_file.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    trace = {
        "material_original_sha256": {p.name:digest(p) for p in (ROOT / "MATERIAL-DE-DESARROLLO").iterdir() if p.is_file()},
        "fuentes_entregadas_sha256": {p.name:digest(p) for p in (WORK / "python").glob("*.py")},
        "nota": ("experimento.json conserva los hashes observados al entrenar. Después se mejoraron "
                 "etiquetas de figuras, maquetación, descubrimiento de rutas, pruebas y empaquetado. "
                 "Arquitectura, entrenamiento, preprocesamiento y selección permanecen iguales; "
                 "cuaderno y script coinciden en las tres matrices."),
    }
    (WORK / "resultados/trazabilidad_final.json").write_text(json.dumps(trace,indent=2,ensure_ascii=False),encoding="utf-8")
    archive = WORK / "entrega_latex_overleaf.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for _, path in sorted(copies,key=lambda pair:str(pair[1])):
            if path.is_relative_to(ROOT / "LATEX"):
                z.write(path,path.relative_to(ROOT / "LATEX"))
    print("Entrega organizada en LATEX, COLAB, PYTHON e IMG.")
    print("Paquete autocontenido para Overleaf:",archive)


if __name__ == "__main__":
    publish()
