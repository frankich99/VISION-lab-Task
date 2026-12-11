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
