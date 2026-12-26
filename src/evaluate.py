
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from dataset import test_loader
from model import DigitRecognitionNN


# STEP 1: Configure the device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = Path("models/best_model.pth")
FIGURES_DIR = Path("figures")


# STEP 2: Load the trained neural network
def load_model():

    model = DigitRecognitionNN().to(DEVICE)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    return model


# STEP 3: Evaluate the model on test data
def evaluate_model(model):

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    all_predictions = []
    all_labels = []

    correct_examples = []
    incorrect_examples = []

    # Disable gradient computation
    with torch.inference_mode(): # disable gradient computation

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # Forward propagation
            outputs = model(images)

            # Calculate loss
            loss = criterion(outputs, labels)

            # Find predicted digits
            predictions = outputs.argmax(dim=1)

            # Accumulate metrics
            total_loss += loss.item() * images.size(0)

            total_correct += (
                predictions == labels
            ).sum().item()

            total_samples += labels.size(0)

            # Store predictions for confusion matrix
            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

            # Collect example images
            for i in range(len(labels)):

                actual = labels[i].item()
                predicted = predictions[i].item()

                example = (
                    images[i].cpu(),
                    actual,
                    predicted
                )

                if predicted == actual:
                    if len(correct_examples) < 10:
                        correct_examples.append(example)
                else:
                    if len(incorrect_examples) < 10:
                        incorrect_examples.append(example)

    average_loss = total_loss / total_samples

    accuracy = 100 * total_correct / total_samples

    print("\n========== TEST RESULTS ==========")
    print(f"Total test images: {total_samples}")
    print(f"Correct predictions: {total_correct}")
    print(f"Incorrect predictions: {total_samples - total_correct}")
    print(f"Test loss: {average_loss:.4f}")
    print(f"Test accuracy: {accuracy:.2f}%")

    return (
        all_labels,
        all_predictions,
        correct_examples,
        incorrect_examples
    )


# STEP 4: Generate confusion matrix
def plot_confusion_matrix(labels, predictions):

    cm = confusion_matrix(
        labels,
        predictions,
        labels=list(range(10))
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=list(range(10))
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    plt.title("MNIST Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "confusion_matrix.png",
        dpi=150
    )

    plt.close(fig)


# STEP 5: Visualize predictions
def visualize_examples(examples, filename, title):

    if not examples:
        print(f"No examples available for {title}")
        return

    fig, axes = plt.subplots(2, 5, figsize=(11, 5))

    for ax in axes.flat:
        ax.axis("off")

    for i, (image, actual, predicted) in enumerate(examples):

        ax = axes.flat[i]

        ax.imshow(
            image.squeeze(),
            cmap="gray"
        )

        ax.set_title(
            f"Actual: {actual}\nPredicted: {predicted}"
        )

        ax.axis("off")

    plt.suptitle(title)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=150
    )

    plt.close(fig)


# STEP 6: Main function
def main():

    FIGURES_DIR.mkdir(exist_ok=True)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run python src/train.py first."
        )

    print("Evaluating on:", DEVICE)

    model = load_model()

    (
        labels,
        predictions,
        correct_examples,
        incorrect_examples
    ) = evaluate_model(model)

    plot_confusion_matrix(labels, predictions)

    visualize_examples(
        correct_examples,
        "correct_predictions.png",
        "Correct Predictions"
    )

    visualize_examples(
        incorrect_examples,
        "incorrect_predictions.png",
        "Incorrect Predictions"
    )

    print("\nEvaluation completed!")
    print("Figures saved in the figures/ directory.")


if __name__ == "__main__":
    main()
