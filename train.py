import os
from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.optim as optim


def accuracy_from_logits(logits, targets):
    preds = torch.argmax(logits, dim=1)
    correct = (preds == targets).sum().item()
    total = targets.size(0)
    return correct / total * 100.0


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(1) == labels).sum().item()
        total_samples += batch_size

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples * 100.0
    return avg_loss, avg_acc


@torch.no_grad()
def eval_one_epoch(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(1) == labels).sum().item()
        total_samples += batch_size

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples * 100.0
    return avg_loss, avg_acc


def train_model(
    model: nn.Module,
    train_loader,
    test_loader,
    epochs: int,
    lr: float,
    weight_decay: float,
    device: str,
    run_name: str,
    out_dir: str,
    sigma_scheduler: Optional[Tuple[Any, Any]] = None,
):
    """
    Train one model (baseline or CBS).

    sigma_scheduler:
        - None for baseline
        - (scheduler, smoother) for CBS
    """
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"{run_name}_log.txt")

    optimizer = optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=0.9,
        weight_decay=weight_decay,
        nesterov=True,
    )
    # Simple step LR schedule
    lr_scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[int(0.5 * epochs), int(0.75 * epochs)],
        gamma=0.1
    )

    history = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
        "sigma": [],
    }

    with open(log_path, "w") as f:
        for epoch in range(epochs):
            # Update sigma if CBS is used
            if sigma_scheduler is not None:
                scheduler, smoother = sigma_scheduler
                sigma = scheduler.sigma_at(epoch)
                smoother.sigma = float(sigma)
            else:
                sigma = 0.0

            train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
            test_loss, test_acc = eval_one_epoch(model, test_loader, device)
            lr_scheduler.step()

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["test_loss"].append(test_loss)
            history["test_acc"].append(test_acc)
            history["sigma"].append(sigma)

            log_line = (
                f"Epoch [{epoch+1:03d}/{epochs:03d}] "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}% | "
                f"Sigma: {sigma:.4f}"
            )
            print(log_line)
            f.write(log_line + "\n")
            f.flush()

    # Save final model
    ckpt_path = os.path.join(out_dir, f"{run_name}_final.pth")
    torch.save(model.state_dict(), ckpt_path)

    return history
