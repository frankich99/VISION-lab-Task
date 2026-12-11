"""Comprueba apartados, posición de implementaciones y salidas inmediatas."""
import ast
import json
from pathlib import Path
import re

import nbformat
from preparar_datos import WORK

EXPECTED_FIGURES = {
    "01_muestras_dataset":3, "02_distribucion":3, "03_preprocesamiento":3,
    "04_arquitectura":4, "accuracy_validacion":6, "perdidas":6,
    "confusion_train":7, "confusion_val":7, "confusion_test":7,
    "08_metricas_por_clase":7, "09_predicciones_correctas":7,
    "10_errores":7, "11_calibracion":7,
}
EXPECTED_IMPLEMENTATIONS = {
    "ImageLoader":3, "SimpleCNN":4, "train_model":5,
    "plot_results":6, "evaluate_model":7,
}


def audit_notebook(path):
    notebook = nbformat.read(path,as_version=4)
    nbformat.validate(notebook)
    sections, figures, definitions, evaluations = [], {}, {}, {}
    code_count, image_count, current = 0, 0, None
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "markdown":
            match = re.match(r"^##\s+(\d+)\)",cell.source)
            if match:
                current = int(match.group(1))
                sections.append(current)
            continue
        if cell.cell_type != "code":
            continue
        code_count += 1
        assert current in range(2,8), f"Código fuera de apartados: celda {index}"
        assert cell.metadata.get("bikes3_section") == current, f"Apartado incorrecto en celda {index}"
        assert cell.execution_count is not None, f"Celda sin ejecutar: {index}"
        assert not any(output.output_type == "error" for output in cell.outputs), f"Error en celda {index}"
        assert "galeria_informe" not in cell.metadata.get("tags",[]), "No debe existir un bloque final de figuras"
        for node in ast.parse(cell.source).body:
            if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in EXPECTED_IMPLEMENTATIONS:
                assert node.name not in definitions, f"Definición duplicada: {node.name}"
                definitions[node.name] = current
        images = [i for i, output in enumerate(cell.outputs) if "image/png" in output.get("data",{})]
        stems = cell.metadata.get("figure_stems",[])
        assert len(images) == len(stems), f"Código y gráfico no coinciden en celda {index}"
        image_count += len(images)
        for stem in stems:
            assert stem not in figures, f"Figura repetida: {stem}"
            figures[stem] = current
        split = cell.metadata.get("evaluation_split")
        if split:
            text = "".join(output.get("text","") for output in cell.outputs)
            assert current == 7 and len(images) == 1
            assert "Accuracy:" in text and "Classification Report:" in text
            assert all(name in text for name in ["bikes","noperson","person"])
            assert "best_model.pt" not in cell.source, "El checkpoint debe cargarse antes de las tres evaluaciones"
            evaluations[split] = index
    assert sections == [2,3,4,5,6,7], f"Apartados de la plantilla alterados: {sections}"
    assert definitions == EXPECTED_IMPLEMENTATIONS, f"Implementaciones mal ubicadas: {definitions}"
    assert figures == EXPECTED_FIGURES, f"Figuras fuera de apartado o ausentes: {figures}"
    assert image_count == 13, "Deben mostrarse 13 figuras sin repeticiones"
    assert list(evaluations) == ["train","val","test"], "Falta una evaluación independiente"
    by_section = {str(section):[name for name, place in figures.items() if place == section]
                  for section in [2,3,4,5,6,7]}
    return {"sections":sections,"notebook_code_cells_executed":code_count,
            "notebook_figure_outputs":image_count,"figures_by_section":by_section,
            "implementations_by_section":definitions,"evaluation_cells":evaluations,
            "outputs_immediately_below_code":True,"final_gallery":False}


if __name__ == "__main__":
    report = audit_notebook(WORK / "colab/CNN_Bikes3_completo.ipynb")
    (WORK / "resultados/estructura_cuaderno.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
