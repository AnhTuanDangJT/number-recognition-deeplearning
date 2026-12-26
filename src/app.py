
import tkinter as tk
from tkinter import messagebox

from pathlib import Path
from PIL import Image, ImageDraw, ImageTk

# Reuse the functions from Part 7
from predict import (
    load_model,
    preprocess_image,
    predict_digit
)


class DigitRecognitionApp:

    def __init__(self, root):

        self.root = root

        self.root.title("Handwritten Digit Recognition")
        self.root.geometry("430x620")
        self.root.resizable(False, False)

        # STEP 1: Load trained model once
        self.model = load_model()

        # STEP 2: Configure drawing area
        self.canvas_size = 280

        self.brush_size = 20

        self.last_x = None
        self.last_y = None

        self.has_drawing = False

        # STEP 3: Create image in memory
        self.image = Image.new(
            "L",
            (self.canvas_size, self.canvas_size),
            color=0
        )

        self.draw = ImageDraw.Draw(self.image)

        # STEP 4: Build interface
        self.create_widgets()

    def create_widgets(self):

        title = tk.Label(
            self.root,
            text="Handwritten Digit Recognition",
            font=("Arial", 17, "bold")
        )

        title.pack(pady=15)

        instruction = tk.Label(
            self.root,
            text="Draw a digit from 0 to 9",
            font=("Arial", 11)
        )

        instruction.pack(pady=5)

        # Drawing canvas
        self.canvas = tk.Canvas(
            self.root,
            width=self.canvas_size,
            height=self.canvas_size,
            bg="black",
            cursor="cross",
            highlightthickness=1,
            highlightbackground="gray"
        )

        self.canvas.pack(pady=10)

        # Mouse event handlers
        self.canvas.bind(
            "<Button-1>",
            self.start_drawing
        )

        self.canvas.bind(
            "<B1-Motion>",
            self.draw_digit
        )

        self.canvas.bind(
            "<ButtonRelease-1>",
            self.stop_drawing
        )

        # Buttons
        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=10)

        predict_button = tk.Button(
            button_frame,
            text="Predict",
            font=("Arial", 12),
            width=12,
            command=self.predict
        )

        predict_button.pack(
            side=tk.LEFT,
            padx=10
        )

        clear_button = tk.Button(
            button_frame,
            text="Clear",
            font=("Arial", 12),
            width=12,
            command=self.clear_canvas
        )

        clear_button.pack(
            side=tk.LEFT,
            padx=10
        )

        # Prediction result
        self.result_label = tk.Label(
            self.root,
            text="Prediction: —",
            font=("Arial", 19, "bold")
        )

        self.result_label.pack(pady=8)

        self.confidence_label = tk.Label(
            self.root,
            text="Confidence: —",
            font=("Arial", 12)
        )

        self.confidence_label.pack()

    # STEP 5: Start drawing
    def start_drawing(self, event):

        self.last_x = event.x
        self.last_y = event.y

        self.has_drawing = True

        radius = self.brush_size / 2

        # Draw a point on the visible canvas
        self.canvas.create_oval(
            event.x - radius,
            event.y - radius,
            event.x + radius,
            event.y + radius,
            fill="white",
            outline="white"
        )

        # Draw the same point on the Pillow image
        self.draw.ellipse(
            (
                event.x - radius,
                event.y - radius,
                event.x + radius,
                event.y + radius
            ),
            fill=255
        )

    # STEP 6: Draw while dragging the mouse
    def draw_digit(self, event):

        if self.last_x is None:
            return

        # Draw on Tkinter canvas
        self.canvas.create_line(
            self.last_x,
            self.last_y,
            event.x,
            event.y,
            fill="white",
            width=self.brush_size,
            capstyle=tk.ROUND,
            smooth=True
        )

        # Draw on the Pillow image
        self.draw.line(
            (
                self.last_x,
                self.last_y,
                event.x,
                event.y
            ),
            fill=255,
            width=self.brush_size,
            joint="curve"
        )

        radius = self.brush_size / 2

        self.draw.ellipse(
            (
                event.x - radius,
                event.y - radius,
                event.x + radius,
                event.y + radius
            ),
            fill=255
        )

        self.last_x = event.x
        self.last_y = event.y

    def stop_drawing(self, event):

        self.last_x = None
        self.last_y = None

    # STEP 7: Clear drawing
    def clear_canvas(self):

        self.canvas.delete("all")

        self.image = Image.new(
            "L",
            (self.canvas_size, self.canvas_size),
            color=0
        )

        self.draw = ImageDraw.Draw(self.image)

        self.last_x = None
        self.last_y = None

        self.has_drawing = False

        self.result_label.config(
            text="Prediction: —"
        )

        self.confidence_label.config(
            text="Confidence: —"
        )

    # STEP 8: Predict the handwritten digit
    def predict(self):

        if not self.has_drawing:
            messagebox.showwarning(
                "No Drawing",
                "Please draw a digit first."
            )
            return

        try:
            # Save current drawing
            image_dir = Path("custom_images")
            image_dir.mkdir(exist_ok=True)

            image_path = image_dir / "drawn_digit.png"

            self.image.save(image_path)

            # Use preprocessing from Part 7
            image_tensor, processed_image = preprocess_image(
                image_path
            )

            # Inference using the trained model
            digit, confidence, probabilities = predict_digit(
                self.model,
                image_tensor
            )

            # Display results
            self.result_label.config(
                text=f"Prediction: {digit}"
            )

            self.confidence_label.config(
                text=f"Confidence: {confidence * 100:.2f}%"
            )

            # Save preprocessed image for debugging
            figures_dir = Path("figures")
            figures_dir.mkdir(exist_ok=True)

            processed_image.save(
                figures_dir / "app_processed_digit.png"
            )

            print("\nPredicted digit:", digit)
            print(f"Confidence: {confidence * 100:.2f}%")

            print("\nClass probabilities:")

            for i, probability in enumerate(
                probabilities.tolist()
            ):
                print(
                    f"Digit {i}: {probability * 100:.2f}%"
                )

        except Exception as error:

            messagebox.showerror(
                "Prediction Error",
                str(error)
            )


# STEP 9: Launch the application
def main():

    root = tk.Tk()

    try:
        app = DigitRecognitionApp(root)

    except Exception as error:
        messagebox.showerror(
            "Startup Error",
            str(error)
        )
        root.destroy()
        return

    root.mainloop()


if __name__ == "__main__":
    main()
