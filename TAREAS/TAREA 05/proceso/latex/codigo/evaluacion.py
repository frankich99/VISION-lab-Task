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
