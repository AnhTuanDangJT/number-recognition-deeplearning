import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms

from model import DigitRecognitionNN


# STEP 1: Device and model path
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = Path("models/best_model.pth")


# STEP 2: Load the trained neural network
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run python src/train.py first."
        )

    model = DigitRecognitionNN().to(DEVICE)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


# STEP 3: Preprocess a custom handwritten digit
def preprocess_image(image_path):
    # Convert the image to grayscale
    image = Image.open(image_path).convert("L")

    # Detect whether the background is white or black
    border_pixels = (
        list(image.crop((0, 0, image.width, 1)).getdata())
        + list(image.crop((0, image.height - 1,
                           image.width, image.height)).getdata())
        + list(image.crop((0, 0, 1, image.height)).getdata())
        + list(image.crop((image.width - 1, 0,
                           image.width, image.height)).getdata())
    )

    average_border = sum(border_pixels) / len(border_pixels)

    # MNIST expects a bright digit on a dark background
    if average_border > 127:
        image = ImageOps.invert(image)

    # Remove very faint background noise
    image = image.point(
        lambda pixel: pixel if pixel > 30 else 0
    )

    # Find the bounding box containing the digit
    bbox = image.getbbox()

    if bbox is None:
        raise ValueError(
            "No digit found. Draw a visible number and try again."
        )

    # Crop empty background around the number
    image = image.crop(bbox)

    # Resize while preserving the aspect ratio
    width, height = image.size

    scale = 20 / max(width, height)

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Center the digit on a 28x28 black canvas
    canvas = Image.new("L", (28, 28), color=0)

    left = (28 - new_width) // 2
    top = (28 - new_height) // 2

    canvas.paste(image, (left, top))

    # Convert to a tensor with values between 0 and 1
    transform = transforms.ToTensor()

    tensor = transform(canvas)

    # Add the batch dimension: [1, 1, 28, 28]
    tensor = tensor.unsqueeze(0)

    return tensor, canvas


# STEP 4: Predict the digit
def predict_digit(model, image_tensor):
    image_tensor = image_tensor.to(DEVICE)

    # No gradients needed for inference
    with torch.inference_mode():
        logits = model(image_tensor)

        # Convert class scores into probabilities
        probabilities = torch.softmax(logits, dim=1)

        # Find the class with the highest probability
        predicted_digit = probabilities.argmax(dim=1).item()

        confidence = probabilities[0, predicted_digit].item()

    return predicted_digit, confidence, probabilities[0]


# STEP 5: Main function
def main():
    parser = argparse.ArgumentParser(
        description="Recognize a handwritten digit."
    )

    parser.add_argument(
        "image",
        nargs="?",
        default="custom_images/my_digit.png",
        help="Path to the digit image"
    )

    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    # Load trained network
    model = load_model()

    # Prepare custom image
    image_tensor, processed_image = preprocess_image(
        image_path
    )

    # Run inference
    digit, confidence, probabilities = predict_digit(
        model,
        image_tensor
    )

    print("\n========== PREDICTION ==========")
    print("Image:", image_path)
    print("Input shape:", image_tensor.shape)
    print("Predicted digit:", digit)
    print(f"Confidence: {confidence * 100:.2f}%")

    print("\nProbabilities for each digit:")

    for i, probability in enumerate(probabilities.tolist()):
        print(f"Digit {i}: {probability * 100:.2f}%")

    # Save the processed image for inspection
    output_dir = Path("figures")
    output_dir.mkdir(exist_ok=True)

    processed_path = output_dir / "processed_custom_digit.png"

    processed_image.save(processed_path)

    print("\nProcessed image saved to:", processed_path)


if __name__ == "__main__":
    main()
