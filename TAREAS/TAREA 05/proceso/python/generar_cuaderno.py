"""Cuaderno por apartados 2--7: cada implementación seguida de sus salidas."""
import ast
import json
import re
import textwrap

import nbformat as nbf
from preparar_datos import ROOT, WORK


def symbols(source):
    return {node.name: ast.get_source_segment(source, node)
            for node in ast.parse(source).body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))}


def generate():
    nodes = symbols((WORK / "python/cnn_utils.py").read_text(encoding="utf-8"))
    original = symbols((ROOT / "MATERIAL-DE-DESARROLLO/cnn_utils.py").read_text(encoding="utf-8"))
    plots = (WORK / "python/generar_figuras.py").read_text(encoding="utf-8")
    plot_nodes = symbols(plots)
    config = json.loads((WORK / "config.json").read_text(encoding="utf-8"))
    academic = dict(re.findall(r"\\newcommand\{\\([^}]+)\}\{([^}]+)\}",
                              (WORK / "latex/autor.tex").read_text(encoding="utf-8")))
    # Se reutiliza el código de cada figura, en vez de ejecutar todas al final.
    def plot_block(start, end):
        begin = plots.index(start)
        finish = plots.index(end, begin)
        return textwrap.dedent(plots[begin:finish]).strip()

    samples = plot_block("    # Muestras de entrenamiento:", "    fig, ax = plt.subplots(figsize=(12, 7))")
    distribution = plot_block("    fig, ax = plt.subplots(figsize=(12, 7))",
                              "    fig, axes = plt.subplots(1, 3, figsize=(12, 6))")
    preprocessing = plot_block("    fig, axes = plt.subplots(1, 3, figsize=(12, 6))",
                               "    fig, ax = plt.subplots(figsize=(14, 7))")
    architecture = plot_block("    fig, ax = plt.subplots(figsize=(14, 7))",
                              "    for figure in plot_results(history, FIG):")
    class_metrics = plot_block('    fig, ax = plt.subplots(figsize=(12, 7))\n    report = metrics["test"]',
                               '    true, pred = np.asarray(metrics["test"]')
    confidence_plot = plot_block('    cal = calibration(metrics["test"])',
                                 '    print("Figuras generadas en", FIG)')
    figure_index = [
        {"stem":"01_muestras_dataset", "section":3},
        {"stem":"02_distribucion", "section":3},
        {"stem":"03_preprocesamiento", "section":3},
        {"stem":"04_arquitectura", "section":4},
        {"stem":"accuracy_validacion", "section":6},
        {"stem":"perdidas", "section":6},
        {"stem":"confusion_train", "section":7},
        {"stem":"confusion_val", "section":7},
        {"stem":"confusion_test", "section":7},
        {"stem":"08_metricas_por_clase", "section":7},
        {"stem":"09_predicciones_correctas", "section":7},
        {"stem":"10_errores", "section":7},
        {"stem":"11_calibracion", "section":7},
    ]
    cells, current_section = [], 0

    def md(text):
        cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))

    def heading(number, title, points, instruction):
        nonlocal current_section
        current_section = number
        md(f"## {number}) {title}\n*({points})*\n\n{instruction}")

    def code(text, figures=None, split=None):
        cell = nbf.v4.new_code_cell(textwrap.dedent(text).strip())
        cell.metadata["bikes3_section"] = current_section
        if figures:
            cell.metadata["figure_stems"] = figures
        if split:
            cell.metadata["evaluation_split"] = split
        cells.append(cell)

    md(f"""
    # Tarea 05 · Bikes3: peatones, no personas y personas con bicicleta
    **{academic['NombreCurso']} — UNSAAC — {academic['SemestreAcademico']}**

    **Estudiante:** {academic['NombreEstudiante']} · **Código:** {academic['CodigoEstudiante']}  
    **Docente:** {academic['NombreDocente']}

    Se conserva la estructura de la plantilla: **apartados 2 a 7**. Cada código
    que genera un resultado lo muestra **inmediatamente debajo**, en su apartado.
    Las 13 figuras están distribuidas en datos (3), arquitectura (4), curvas (6)
    y evaluación (7); no se agrupan ni se repiten al final.

    Clases: **0 = bikes**, **1 = noperson**, **2 = person**.
    Ejecutar todas las celdas en orden. En Colab solo se necesita subir `bikes3.zip`.
    La semilla y CPU son las del informe; otra versión de las librerías puede cambiar
    ligeramente los resultados. Los valores de las fotos de clase son ejemplos,
    no valores que este cuaderno deba copiar.
    """)

    heading(2, "Carga de datos y librerías a utilizar", "2 puntos",
            "Incluya las librerías y las utilidades proporcionadas en clases. Cargue el dataset.")
    code("""
    import importlib.util
    import subprocess
    import sys
    dependencies = {"torch":"torch", "torchvision":"torchvision", "PIL":"Pillow",
                    "numpy":"numpy", "matplotlib":"matplotlib", "sklearn":"scikit-learn"}
    missing = [package for module, package in dependencies.items()
               if importlib.util.find_spec(module) is None]
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])

    from pathlib import Path, PurePosixPath
    from collections import Counter
    import json, zipfile, hashlib, random, time, csv
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
    import torchvision
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    import numpy as np
    from PIL import Image, ImageOps
    from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
    print("Python:",sys.version.split()[0],"| PyTorch:",torch.__version__,"| torchvision:",torchvision.__version__)
    """)
    md("""
    **Compatibilidad con el material.** Se reutilizan sin cambios la clase base docente
    en el apartado 4 y las funciones docentes de curvas en el apartado 6.
    Los cuatro nombres ausentes en el archivo original se implementan donde corresponden:
    `ImageLoader` (3), `train_model` (5), `plot_results` (6) y `evaluate_model` (7).
    El archivo docente completo se conserva sin modificaciones en la entrega.
    """)
    code('CLASSES = ["bikes", "noperson", "person"]\n'
         'LABELS = ["Bicicletas", "No personas", "Personas"]\n'
         'COLORS = ["#2563eb", "#0d9488", "#ea580c"]\n\n' + nodes["seed_everything"] + "\n\n" +
         "CONFIG = " + repr(config) + "\n" + textwrap.dedent("""
    seed_everything(CONFIG["seed"])
    torch.set_num_threads(CONFIG["cpu_threads"])
    device = torch.device(CONFIG["device"])
    IN_COLAB = "google.colab" in sys.modules
    BASE = Path.cwd().parent if Path.cwd().name.lower() == "colab" else Path.cwd()
    PROJECT = BASE / "proceso" if (BASE / "proceso/config.json").is_file() else BASE
    # La salida es relativa para que el cuaderno funcione igual en Colab, Drive
    # o Classroom, sin exponer la ruta del equipo donde se generó.
    OUTPUT = Path("salidas_cuaderno")
    FIG = OUTPUT / "img"
    RESULTS = OUTPUT
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    candidates = ([Path("bikes3.zip")] if IN_COLAB else
                  [PROJECT / "../MATERIAL-DE-DESARROLLO/bikes3.zip",
                   PROJECT / "MATERIAL-DE-DESARROLLO/bikes3.zip",
                   PROJECT / "bikes3.zip", Path.cwd() / "bikes3.zip"])
    archive = next((p.resolve() for p in candidates if p.is_file()), None)
    if archive is None:
        try:
            from google.colab import files
        except ImportError:
            raise FileNotFoundError("Coloque bikes3.zip junto al cuaderno.")
        print("Seleccione el ZIP Bikes3 proporcionado por el docente.")
        uploaded = files.upload()
        selected = [name for name in uploaded if name.lower().endswith(".zip")]
        if len(selected) != 1:
            raise ValueError("Seleccione únicamente el archivo ZIP del dataset.")
        archive = Path(selected[0]).resolve()
    DATA_ROOT = OUTPUT / "datos"
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            parts = PurePosixPath(member.filename).parts
            if (len(parts) == 4 and parts[0] == "bikes3"
                and parts[1] in ["train","val","test"] and parts[2] in CLASSES
                and PurePosixPath(parts[-1]).suffix.lower() == ".png"
                and not any(p in [".",".."] for p in parts)):
                target = DATA_ROOT.joinpath(*parts)
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(z.read(member))
    DATA_DIR = DATA_ROOT / "bikes3"
    print("Dataset:",archive.name,"| Dispositivo:",device)
    print("SHA256:",hashlib.sha256(archive.read_bytes()).hexdigest())
    """).strip())
    code("""
    # Utilidad común: guarda y muestra la figura en la celda que la produce.
    def save(fig, name):
        for ext in ["png", "pdf"]:
            fig.savefig(FIG / f"{name}.{ext}", dpi=240, bbox_inches="tight", facecolor="white")
        plt.show()
        plt.close(fig)

    plt.rcParams.update({"font.size":14,"axes.titlesize":20,"axes.labelsize":16,
                         "xtick.labelsize":13,"ytick.labelsize":13,
                         "axes.spines.top":False,"axes.spines.right":False})
    """)

    heading(3, "Definición de conjuntos de Train/Val/Test", "1 punto",
            "Defina los tres conjuntos usando ImageLoader. Compruebe tamaños, clases y ejemplos.")
    code(nodes["Letterbox"] + "\n\n" + nodes["ImageLoader"] + "\n\n" + textwrap.dedent("""
    train_dataset = ImageLoader(path=DATA_DIR / "train")
    val_dataset = ImageLoader(path=DATA_DIR / "val")
    test_dataset = ImageLoader(path=DATA_DIR / "test")
    generator = torch.Generator().manual_seed(CONFIG["seed"])
    train_loader = DataLoader(train_dataset,batch_size=CONFIG["batch_size"],
                              shuffle=True,generator=generator,num_workers=0)
    train_eval_loader = DataLoader(train_dataset,batch_size=CONFIG["batch_size"],shuffle=False)
    val_loader = DataLoader(val_dataset,batch_size=CONFIG["batch_size"],shuffle=False)
    test_loader = DataLoader(test_dataset,batch_size=CONFIG["batch_size"],shuffle=False)
    train = train_dataset
    print("Size image:",tuple(train_dataset[0][0].shape))
    print("Classes:",train_dataset.classes,train_dataset.class_to_idx)
    for name, ds in [("Train",train_dataset),("Val",val_dataset),("Test",test_dataset)]:
        print(name,len(ds),"| por clase:",dict(Counter(ds.targets)))
    assert [len(ds) for ds in [train_dataset,val_dataset,test_dataset]] == [450,60,252]
    """).strip())
    md("### Auditoría de las imágenes")
    code("""
    counts, sizes, modes, pixel_groups = Counter(), Counter(), Counter(), {}
    for split, dataset in [("train",train_dataset),("val",val_dataset),("test",test_dataset)]:
        for path, label in dataset.samples:
            with Image.open(path) as image:
                image.load()
                sizes[f"{image.width}x{image.height}"] += 1
                modes[image.mode] += 1
                rgb = image.convert("RGB")
                digest = hashlib.sha256(rgb.tobytes()+str(rgb.size).encode()).hexdigest()
            pixel_groups.setdefault(digest,[]).append(Path(path).relative_to(DATA_DIR).as_posix())
            counts[f"{split}/{CLASSES[label]}"] += 1
    audit = {"n_images":sum(counts.values()),"counts":dict(counts),"sizes":dict(sizes),
             "modes":dict(modes),"duplicate_pixel_groups":[v for v in pixel_groups.values() if len(v)>1],
             "archive_sha256":hashlib.sha256(archive.read_bytes()).hexdigest()}
    (OUTPUT / "auditoria_dataset.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(json.dumps(audit,indent=2))
    assert audit["n_images"] == 762 and audit["sizes"] == {"96x160":762}
    assert audit["modes"] == {"L":762}
    """)
    md("### Distribución por clase y partición\nEl código siguiente produce la gráfica que aparece debajo.")
    code(distribution, figures=["02_distribucion"])
    md("### Ejemplos del dataset\nCuatro imágenes de entrenamiento por clase, con selección equiespaciada.")
    code(samples, figures=["01_muestras_dataset"])
    md("### Preprocesamiento utilizado\nGris replicado a RGB, letterbox sin deformación y tensor en [0,1]. No hay aumento de datos.")
    code(preprocessing, figures=["03_preprocesamiento"])

    heading(4, "Definición del modelo CNN", "4 puntos",
            "Defina la clase de la arquitectura CNN a utilizar y verifique sus dimensiones.")
    md("Se reutiliza la clase base del docente y se conserva SimpleCNN. La salida son logits, sin Softmax previo a la pérdida.")
    code(original["accuracy"] + "\n\n" + original["ImageClassificationBase"] + "\n\n" +
         nodes["SimpleCNN"] + "\n\n" + textwrap.dedent("""
    model = SimpleCNN(num_classes=3).to(device)
    print(model)
    print("Parámetros entrenables:",sum(p.numel() for p in model.parameters()))
    assert model(torch.zeros(2,3,64,64,device=device)).shape == (2,3)
    """).strip())
    md("### Diagrama de la arquitectura\nCada bloque muestra la dimensión de salida y sus parámetros.")
    code(architecture, figures=["04_arquitectura"])

    heading(5, "Entrenamiento", "5 puntos", "Entrene el modelo definido en el paso anterior y guarde best_model.pt.")
    md("""
    El auxiliar interno solo calcula las métricas necesarias al cierre de cada época.
    La función de **evaluación final con reporte y matriz** se implementa en el apartado 7.
    Se conserva la configuración del informe: Adam, lr=0.001, batch=32, máximo 50 épocas,
    paciencia 12 y semilla 42. El ejemplo de 15 épocas de las fotos no reemplaza este experimento.
    """)
    internal_eval = "@torch.no_grad()\n" + nodes["evaluate_model"].replace(
        "def evaluate_model(","def _evaluate_batches(",1)
    train_code = nodes["train_model"].replace("val = evaluate_model(","val = _evaluate_batches(",1)
    code(internal_eval + "\n\n" + train_code)
    code("""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(),lr=CONFIG["learning_rate"],
                            weight_decay=CONFIG["weight_decay"])
    epochs = CONFIG["epochs"]
    start = time.perf_counter()
    history = train_model(model,train_loader,val_loader,criterion,optimizer,
                          epochs=epochs,patience=CONFIG["patience"],device=device,
                          save_path=OUTPUT / "best_model.pt")
    (OUTPUT / "historial.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
    best = max(history,key=lambda row:(row["val_acc"],-row["val_loss"]))
    print(f"Tiempo: {time.perf_counter()-start:.2f} s")
    print("Mejor época:",best["epoch"],"| Val accuracy:",f"{best['val_acc']:.2%}")
    print("Guardados: best_model.pt y last_model.pt")
    """)
    md("La tabla anterior es la salida real del entrenamiento. Las curvas solicitadas se muestran a continuación, en el apartado 6.")

    heading(6, "Gráficas de desempeño", "1 punto",
            "Despliegue accuracy de validación vs. épocas y loss de training y validación vs. épocas.")
    code(original["plot_accuracies"] + "\n\n" + original["plot_losses"] + "\n\n" + nodes["plot_results"])
    code("""
    figures = plot_results(history, save_dir=FIG)
    plt.show()
    for figure in figures:
        plt.close(figure)
    """, figures=["accuracy_validacion","perdidas"])
    md("La línea vertical marca el checkpoint seleccionado. La pérdida de entrenamiento es online; la evaluación final usa sus pesos fijos. La divergencia posterior de pérdidas es compatible con sobreajuste.")

    heading(7, "Evaluación del desempeño", "2 puntos",
            "Calcule las matrices de confusión y el accuracy de training, validation y testing usando el mejor modelo (best_model.pt).")
    md("### Cargar el mejor modelo\nSe carga el checkpoint seleccionado con validación, no el último estado.")
    code("""
    model.load_state_dict(torch.load(OUTPUT / "best_model.pt",map_location=device,weights_only=True))
    model = model.to(device)
    model.eval()
    results = {}
    metrics = results
    test = test_dataset
    selections = {}
    print("Cargado: best_model.pt | Época:",best["epoch"])
    """)
    md("### Implementación de evaluate_model\nCada llamada imprime accuracy y Classification Report, y muestra inmediatamente su matriz, como en las fotos.")
    code("""
    @torch.no_grad()
    def evaluate_model(model, loader, set_name="Training", device="cpu"):
        mapping = {"Training":("train","Entrenamiento"),
                   "Validation":("val","Validación"),"Testing":("test","Prueba")}
        split, title = mapping[set_name]
        result = _evaluate_batches(model,loader,set_name=split,device=device,verbose=False)
        cm = np.asarray(result["confusion_matrix"])
        correct = int(cm.trace())
        print("="*20,set_name,"Evaluation","="*20)
        print(f"Accuracy: {result['accuracy']:.4f} ({correct}/{result['n']})")
        print(f"Macro-F1: {result['macro_f1']:.4f} | Loss: {result['loss']:.4f}")
        print("Classification Report:")
        print(classification_report(result["y_true"],result["y_pred"],labels=[0,1,2],
                                    target_names=CLASSES,digits=4,zero_division=0))
        percentages = cm / cm.sum(axis=1,keepdims=True) * 100
        fig, ax = plt.subplots(figsize=(9,8))
        im = ax.imshow(percentages,cmap="Blues",vmin=0,vmax=100)
        for row in range(3):
            for col in range(3):
                ax.text(col,row,f"{cm[row,col]}\\n({percentages[row,col]:.1f} %)",
                        ha="center",va="center",fontsize=22,
                        color="white" if percentages[row,col]>55 else "#0f172a")
        ax.set_xticks(range(3),LABELS)
        ax.set_yticks(range(3),LABELS)
        ax.set_xlabel("Clase predicha",labelpad=15)
        ax.set_ylabel("Clase real",labelpad=15)
        ax.set_title(f"{title}: matriz de confusión\\nExactitud = {result['accuracy']:.2%}",pad=20)
        fig.colorbar(im,ax=ax,fraction=0.046,pad=0.04,label="Porcentaje por clase real")
        fig.tight_layout()
        save(fig,f"confusion_{split}")
        with (OUTPUT / f"predicciones_{split}.csv").open("w",newline="",encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["path","real","predicted","p_bikes","p_noperson","p_person"])
            for (path,_), true, pred, prob in zip(loader.dataset.samples,result["y_true"],
                                                  result["y_pred"],result["probabilities"]):
                writer.writerow([Path(path).relative_to(DATA_DIR).as_posix(),true,pred,*prob])
        return result
    """)
    for split, title, loader in [("train","Training","train_eval_loader"),
                                  ("val","Validation","val_loader"),("test","Testing","test_loader")]:
        md(f"### {title}: accuracy, reporte y matriz")
        code(f'results["{split}"] = evaluate_model(model,{loader},set_name="{title}",device=device)',
             figures=[f"confusion_{split}"],split=split)
    md("### Comparación por clase en Testing\nLas barras se calculan con las predicciones evaluadas arriba.")
    code(class_metrics, figures=["08_metricas_por_clase"])
    md("### Ejemplos correctos de Testing\nPrimeros tres aciertos por clase en orden de archivo; no se escogen solo los de mayor confianza.")
    code(plot_nodes["prediction_grid"] + "\n\n" + textwrap.dedent("""
    true, pred = np.asarray(metrics["test"]["y_true"]),np.asarray(metrics["test"]["y_pred"])
    indices = []
    for label in range(3):
        candidates = np.where((true==label)&(true==pred))[0]
        indices.extend(candidates[:3].tolist())
    selections["correct"] = prediction_grid(test,metrics["test"],indices,"09_predicciones_correctas",
                                           "Prueba: primeros tres aciertos por clase (orden de archivo)")
    """).strip(), figures=["09_predicciones_correctas"])
    md("### Errores de Testing\nHasta nueve errores de mayor confianza. Un Softmax alto no garantiza que la respuesta sea correcta.")
    code("""
    errors = np.where(true!=pred)[0]
    confidence = np.asarray(metrics["test"]["probabilities"]).max(axis=1)
    indices = errors[np.argsort(-confidence[errors],kind="stable")][:9]
    selections["errors"] = prediction_grid(test,metrics["test"],indices,"10_errores",
                                          "Prueba: hasta nueve errores de mayor confianza")
    """, figures=["10_errores"])
    md("### Confianza y calibración exploratoria\nSe describe la confianza sin ajustar pesos ni umbrales con prueba.")
    code(plot_nodes["calibration"] + "\n\n" + confidence_plot + '\nprint("ECE:",f"{cal[\'ece\']:.4f}")',
         figures=["11_calibracion"])
    md("### Comprobaciones y archivos de salida")
    code("FIGURE_INDEX = " + repr(figure_index) + "\n" + textwrap.dedent("""
    for split, expected in [("train",450),("val",60),("test",252)]:
        result = results[split]
        cm = np.asarray(result["confusion_matrix"])
        assert cm.sum() == result["n"] == expected
        assert np.isclose(cm.trace()/expected,result["accuracy"])
        assert np.array_equal(np.argmax(result["probabilities"],axis=1),result["y_pred"])
        assert np.allclose(np.sum(result["probabilities"],axis=1),1,atol=1e-6)
    assert len(FIGURE_INDEX) == 13
    assert all((FIG / f"{item['stem']}.{ext}").is_file()
               for item in FIGURE_INDEX for ext in ["png","pdf"])
    (OUTPUT / "metricas.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    (OUTPUT / "indice_figuras.json").write_text(json.dumps(FIGURE_INDEX,indent=2),encoding="utf-8")
    print("Comprobaciones correctas. Las 13 figuras están en sus apartados.")
    print("Prueba:",f"{results['test']['accuracy']:.2%}","| Macro-F1:",f"{results['test']['macro_f1']:.4f}")
    export_path = OUTPUT / "resultados_bikes3_colab.zip"
    with zipfile.ZipFile(export_path, "w", compression=zipfile.ZIP_DEFLATED) as archive_file:
        for file in sorted(OUTPUT.rglob("*")):
            if file.is_file() and file != export_path:
                archive_file.write(file, file.relative_to(OUTPUT))
    print("Resultados, pesos, CSV y figuras guardados en: salidas_cuaderno/")
    print("ZIP autocontenido: salidas_cuaderno/resultados_bikes3_colab.zip")
    """).strip())
    md("""
    ### Conclusiones
    - Se evaluó el mejor modelo en los tres conjuntos, con un reporte y una matriz bajo cada llamada.
    - La confusión principal es entre ciclistas y peatones. El baseline de una sola clase es 33,33 %.
    - Validación tiene 60 imágenes; un error cambia su exactitud en 1,67 puntos porcentuales.
    - No se certifica independencia de escenas por la sola ausencia de duplicados exactos.
    - Es un clasificador académico global, no un detector ni un sistema de seguridad vial.
    - Las instrucciones de reproducción y el informe sin bibliografía se conservan en la entrega.
    """)

    notebook = nbf.v4.new_notebook(cells=cells,metadata={
        "kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python","version":"3.12"},
        "colab":{"name":"CNN_Bikes3_completo.ipynb","provenance":[]},
        "authors":[{"name":academic["NombreEstudiante"]}],
        "bikes3_layout":"apartados_2_a_7_con_salidas_inmediatas",
    })
    for i, cell in enumerate(cells):
        if cell.cell_type == "code":
            compile(cell.source,f"celda_{i}","exec")
    path = WORK / "colab/CNN_Bikes3_completo.ipynb"
    path.parent.mkdir(parents=True,exist_ok=True)
    nbf.write(notebook,path)
    print("Cuaderno reestructurado por apartados:",path)


if __name__ == "__main__":
    generate()
