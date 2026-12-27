# Handwritten Digit Recognition with PyTorch

A simple deep learning project I built while learning how neural networks work. The goal is to recognize handwritten digits (0–9) using a model I trained myself, rather than a pretrained model.

## What I built

- A neural network trained on the **MNIST** handwritten digit dataset.
- A Python app where I can draw a digit with my mouse and get a prediction.
- Experiments to see how **optimizers** and **learning rates** affect training.

## How it works

Each MNIST image is **28 × 28 pixels**. My model:

1. Flattens the image into 784 numbers.
2. Passes them through two hidden layers (256 and 128 neurons) with ReLU.
3. Produces 10 scores, one for each digit from 0 to 9.

I trained the model using PyTorch, cross-entropy loss, backpropagation, and mini-batch SGD.

## Results

My original model reached:

- **95.66%** training accuracy after 20 epochs.
- **94.73%** best validation accuracy.

I also tested different learning rates for five epochs:

| Learning rate    | Validation accuracy (approx.) |
| ---              | ---                          |
| 0.0001           | 10%                           |
| 0.01             | 90%                           |
| 1.0              | 96%                           |
| 3.0, 10.0, 100.0 | Around 10%                    |

**What I learned:** A very small learning rate can make learning slow. A very large learning rate can prevent the model from learning. In my experiments, `1.0` performed best, but the best learning rate depends on the model and training setup.

![Learning rate comparison](figures/learning_rate_accuracy.png)

## Run the project

Install the required Python packages:

```bash
pip install -r requirements.txt
```

Train the model (this also downloads MNIST if needed):

```bash
python src/train.py
```

Open the drawing app:

```bash
python src/app.py
```

Draw a digit and click **Predict**. You can also evaluate the model or run the learning-rate experiment:

```bash
python src/evaluate.py
python experiments/compare_learning_rates.py
```

**Note:** The trained model file is not uploaded to GitHub, so you must train the model before using the app.

## What I want to improve

My model sometimes confuses my handwritten **4** with a **9**, even though it performs well on MNIST. In the future, I want to explore better preprocessing and convolutional neural networks (CNNs).

---

Built as part of my journey learning deep learning and putting theory into practice.
