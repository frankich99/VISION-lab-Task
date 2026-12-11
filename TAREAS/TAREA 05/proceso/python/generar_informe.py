"""Inyecta métricas medidas, copia figuras y compila el informe autocontenido."""
import ast
import json
from math import sqrt
from pathlib import Path
import shutil
import subprocess

from preparar_datos import WORK


def number(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def generate(compile_pdf=True):
    results, latex = WORK / "resultados", WORK / "latex"
    metrics = json.loads((results / "metricas.json").read_text(encoding="utf-8"))
    exp = json.loads((results / "experimento.json").read_text(encoding="utf-8"))
    cal = json.loads((results / "calibracion.json").read_text(encoding="utf-8"))
    test = metrics["test"]
    n, p, z = test["n"], test["accuracy"], 1.96
    center = (p + z*z/(2*n)) / (1+z*z/n)
    radius = z / (1+z*z/n) * sqrt(p*(1-p)/n + z*z/(4*n*n))
    correct = sum(test["confusion_matrix"][i][i] for i in range(3))
    values = {
        "TrainAcc": number(metrics["train"]["accuracy"]*100),
        "ValAcc": number(metrics["val"]["accuracy"]*100),
        "TestAcc": number(p*100), "TestFone": number(test["macro_f1"],4),
        "BestEpoch": str(exp["best_epoch"]), "EpochsCompleted": str(exp["epochs_completed"]),
        "BestValLoss": number(exp["best_val_loss"],4),
        "PythonVersion": exp["python"], "TorchVersion": exp["torch"],
        "VisionVersion": exp["torchvision"], "LoopSeconds": number(exp["training_loop_seconds"]),
        "WallSeconds": number(exp["training_wall_seconds_including_snapshots"]),
        "TestCorrect": str(correct), "TestErrors": str(n-correct),
        "BaselineGain": number((p-1/3)*100),
        "GeneralizationGap": number((metrics["train"]["accuracy"]-p)*100),
        "WilsonLow": number((center-radius)*100), "WilsonHigh": number((center+radius)*100),
        "CrossErrorsShare": number((test["confusion_matrix"][0][2]+test["confusion_matrix"][2][0])/(n-correct)*100),
        "MeanConfidence": number(cal["mean_confidence"]*100),
        "EceValue": number(cal["ece"],4), "EcePercent": number(cal["ece"]*100),
        "FechaExperimento": "7 de noviembre de 2026",
    }
    (latex / "datos_resultados.tex").write_text(
        "% Generado desde resultados reales. No editar manualmente.\n" +
        "\n".join(f"\\newcommand{{\\{name}}}{{{value}}}" for name,value in values.items())+"\n", encoding="utf-8")
    table = [r"\begin{tabular}{lrrrrr}\toprule",
             r"Conjunto & $N$ & Aciertos & Accuracy (\%) & Macro-F1 & Pérdida\\\midrule"]
    for split, name in [("train","Entrenamiento"),("val","Validación"),("test","Prueba")]:
        row = metrics[split]
        hits = sum(row["confusion_matrix"][i][i] for i in range(3))
        table.append(f"{name} & {row['n']} & {hits} & {number(row['accuracy']*100)} & "
                     f"{number(row['macro_f1'],4)} & {number(row['loss'],4)}" + r"\\")
    table.append(r"\bottomrule\end{tabular}")
    (latex / "tabla_global.tex").write_text("\n".join(table), encoding="utf-8")
    table = [r"\begin{tabular}{lrrrr}\toprule",
             r"Clase & Precisión & Sensibilidad & F1 & Soporte\\\midrule"]
    report = test["classification_report"]
    for cls, name in [("bikes","Bicicletas"),("noperson","No personas"),("person","Personas"),("macro avg","Promedio macro")]:
        row = report[cls]
        table.append(f"{name} & {number(row['precision'],4)} & {number(row['recall'],4)} & "
                     f"{number(row['f1-score'],4)} & {int(row['support'])}" + r"\\")
    table.append(r"\bottomrule\end{tabular}")
    (latex / "tabla_clases.tex").write_text("\n".join(table), encoding="utf-8")
    (latex / "img").mkdir(exist_ok=True)
    for image in (WORK / "img").glob("*"):
        if image.suffix in [".pdf", ".png"]:
            shutil.copy2(image, latex / "img" / image.name)
    source = (WORK / "python/cnn_utils.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    nodes = {node.name: ast.get_source_segment(source,node)
             for node in tree.body if isinstance(node, (ast.FunctionDef,ast.ClassDef))}
    snippets = {"datos.py": nodes["Letterbox"]+"\n\n"+nodes["ImageLoader"],
                "modelo.py": nodes["SimpleCNN"], "entrenamiento.py":nodes["train_model"],
                "evaluacion.py":"@torch.no_grad()\n"+nodes["evaluate_model"]}
    (latex / "codigo").mkdir(exist_ok=True)
    for name, text in snippets.items():
        (latex / "codigo" / name).write_text(text+"\n", encoding="utf-8")
    if compile_pdf:
        for attempt in range(2):
            result = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                                     cwd=latex, capture_output=True)
            (latex / f"compilacion_{attempt+1}.log").write_bytes(result.stdout+result.stderr)
            if result.returncode:
                print(result.stdout.decode("utf-8",errors="replace")[-7000:])
                raise RuntimeError(f"Error LaTeX; consulte {latex / 'main.log'}")
        print("Informe compilado:", latex / "main.pdf")


if __name__ == "__main__":
    generate()
