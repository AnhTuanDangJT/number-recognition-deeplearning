import sys
import csv
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader


# STEP 1: Import our existing model and dataset
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset import train_dataset, val_loader
from model import DigitRecognitionNN


# STEP 2: Experiment configuration
LEARNING_RATES = [0.01, 1.0, 3.0, 10.0, 100.0]
EPOCHS = 5
BATCH_SIZE = 64
SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

FIGURE_DIR = ROOT / "figures"
RESULT_DIR = ROOT / "experiments" / "results"

FIGURE_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# STEP 3: Train the model for one epoch
def train_one_epoch(model, train_loader, optimizer, criterion):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # Clear old gradients
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Detect unstable training
        if not torch.isfinite(loss).item():
            return None

        # Backpropagation
        loss.backward()

        # Update weights using the chosen learning rate
        optimizer.step()

        # Track training metrics
        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        correct += (
            outputs.argmax(dim=1) == labels
        ).sum().item()
        total += batch_size

    return total_loss / total, 100 * correct / total


# STEP 4: Evaluate without updating weights
def validate(model, criterion):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if not torch.isfinite(loss).item():
                return None

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()
            total += batch_size

    return total_loss / total, 100 * correct / total


# STEP 5: Run experiment for one learning rate
def run_experiment(learning_rate):

    print(f"\n===== Learning Rate: {learning_rate} =====")

    # Same initial weights for every experiment
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    model = DigitRecognitionNN().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    # Use basic mini-batch SGD in every experiment
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate
    )

    # Same data shuffling order for each learning rate
    generator = torch.Generator().manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0
    )

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    for epoch in range(EPOCHS):

        training_result = train_one_epoch(
            model, train_loader, optimizer, criterion
        )

        if training_result is None:
            print("Training stopped: non-finite loss detected.")
            break

        train_loss, train_acc = training_result

        validation_result = validate(model, criterion)

        if validation_result is None:
            print("Training stopped: non-finite validation loss.")
            break

        val_loss, val_acc = validation_result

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


# STEP 6: Compare learning curves
def plot_comparison(results, metric, filename, title):

    plt.figure(figsize=(9, 5))

    for learning_rate, history in results.items():

        values = history[metric]
        epochs = range(1, len(values) + 1)

        plt.plot(
            epochs,
            values,
            marker="o",
            label=f"LR = {learning_rate}"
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


# STEP 7: Save actual measurements to CSV
def save_results(results):

    output_path = RESULT_DIR / "learning_rate_comparison.csv"

    with open(output_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "learning_rate",
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy"
        ])

        for rate, history in results.items():

            for i in range(len(history["train_loss"])):

                writer.writerow([
                    rate,
                    i + 1,
                    history["train_loss"][i],
                    history["train_accuracy"][i],
                    history["val_loss"][i],
                    history["val_accuracy"][i]
                ])

    print("\nResults saved to:", output_path)


# STEP 8: Run the experiments
def main():

    print("Device:", DEVICE)

    results = {}

    for learning_rate in LEARNING_RATES:

        results[learning_rate] = run_experiment(
            learning_rate
        )

    plot_comparison(
        results,
        "train_loss",
        "learning_rate_loss.png",
        "Training Loss for Different Learning Rates"
    )

    plot_comparison(
        results,
        "val_accuracy",
        "learning_rate_accuracy.png",
        "Validation Accuracy for Different Learning Rates"
    )

    save_results(results)

    print("\n===== FINAL COMPARISON =====")

    for rate, history in results.items():

        if history["val_accuracy"]:

            best_accuracy = max(
                history["val_accuracy"]
            )

            print(
                f"LR = {rate}: "
                f"Best Validation Accuracy = {best_accuracy:.2f}%"
            )

        else:
            print(f"LR = {rate}: No valid epoch completed")

    print("\nLearning rate experiments completed!")


if __name__ == "__main__":
    main()
