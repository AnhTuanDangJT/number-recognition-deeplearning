
import sys
import csv
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader


# Allow imports from the src directory
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset import train_loader, val_loader
from model import DigitRecognitionNN


# STEP 1: Configure the experiment
EPOCHS = 5
BATCH_SIZE = 64
SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

FIGURE_DIR = ROOT / "figures"
RESULT_DIR = ROOT / "experiments" / "results"

FIGURE_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)


# STEP 2: Define the optimizers
def create_optimizer(name, model):

    if name == "SGD":
        return torch.optim.SGD(
            model.parameters(),
            lr=0.01
        )

    elif name == "Momentum":
        return torch.optim.SGD(
            model.parameters(),
            lr=0.01,
            momentum=0.9
        )

    elif name == "Adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=0.001
        )

    else:
        raise ValueError(f"Unknown optimizer: {name}")


# STEP 3: Train for one epoch
def train_one_epoch(model, loader, optimizer, criterion):

    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        # Track performance
        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_correct += (
            outputs.argmax(dim=1) == labels
        ).sum().item()

        total_samples += batch_size

    return (
        total_loss / total_samples,
        100 * total_correct / total_samples
    )


# STEP 4: Evaluate on validation data
def validate(model, criterion):

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.inference_mode():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()

            total_samples += batch_size

    return (
        total_loss / total_samples,
        100 * total_correct / total_samples
    )


# STEP 5: Run an experiment for one optimizer
def run_experiment(name):

    print(f"\n========== {name} ==========")

    # Same starting weights for every optimizer
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    model = DigitRecognitionNN().to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = create_optimizer(name, model)

    # Same shuffle sequence for each optimizer
    experiment_loader = DataLoader(
        train_loader.dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        num_workers=0
    )

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    for epoch in range(EPOCHS):

        train_loss, train_acc = train_one_epoch(
            model,
            experiment_loader,
            optimizer,
            criterion
        )

        val_loss, val_acc = validate(
            model,
            criterion
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)

        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}%"
        )

    return history


# STEP 6: Plot training loss comparison
def plot_results(results, metric, filename, title):

    plt.figure(figsize=(9, 5))

    for optimizer_name, history in results.items():

        epochs = range(1, EPOCHS + 1)

        plt.plot(
            epochs,
            history[metric],
            marker="o",
            label=optimizer_name
        )

    plt.xlabel("Epoch")
    plt.ylabel(
        "Accuracy (%)" if "accuracy" in metric else "Loss"
    )

    plt.title(title)
    plt.xticks(range(1, EPOCHS + 1))
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=150
    )

    plt.close()


# STEP 7: Export experiment results
def save_results(results):

    csv_path = RESULT_DIR / "optimizer_comparison.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "optimizer",
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy"
        ])

        for name, history in results.items():

            for epoch in range(EPOCHS):

                writer.writerow([
                    name,
                    epoch + 1,
                    history["train_loss"][epoch],
                    history["train_accuracy"][epoch],
                    history["val_loss"][epoch],
                    history["val_accuracy"][epoch]
                ])

    print("\nResults saved:", csv_path)


# STEP 8: Run all experiments
def main():

    print("Device:", DEVICE)

    optimizer_names = [
        "SGD",
        "Momentum",
        "Adam"
    ]

    results = {}

    for name in optimizer_names:
        results[name] = run_experiment(name)

    # Compare training losses
    plot_results(
        results,
        metric="train_loss",
        filename="optimizer_loss_comparison.png",
        title="Training Loss: SGD vs Momentum vs Adam"
    )

    # Compare validation accuracy
    plot_results(
        results,
        metric="val_accuracy",
        filename="optimizer_accuracy_comparison.png",
        title="Validation Accuracy: SGD vs Momentum vs Adam"
    )

    save_results(results)

    print("\n========== FINAL COMPARISON ==========")

    for name, history in results.items():

        best_accuracy = max(history["val_accuracy"])

        print(
            f"{name}: "
            f"Best Validation Accuracy = {best_accuracy:.2f}%"
        )

    print("\nExperiments completed!")


if __name__ == "__main__":
    main()
