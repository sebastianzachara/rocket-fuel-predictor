# Rocket Fuel Predictor — Linear Regression from Scratch

A simple, from-scratch implementation of a **Linear Regression** model trained via **Batch Gradient Descent** using pure Python and NumPy (without high-level ML libraries such as `scikit-learn`).

In a **Space Software** scenario, the model learns to estimate the total propellant required for a rocket launch based on payload mass, using synthetic telemetry modeled after SpaceX Falcon 9 parameters.

---

## Mathematical Formulation

The model approximates the linear relationship between payload mass $x$ and fuel consumption $\hat{y}$:

$$\hat{y} = w \cdot x + b$$

Where:
* $x$ — payload mass in metric tons
* $w$ — fuel-to-payload weight coefficient (tons of fuel per ton of payload)
* $b$ — base fuel required to lift the empty launch vehicle (bias)

### Cost Function (MSE)
Model performance is evaluated using the **Mean Squared Error (MSE)**:

$$J(w, b) = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2$$

### Gradient Descent Optimization
Parameters $w$ and $b$ are updated iteratively in the opposite direction of the cost function's partial derivatives:

$$\frac{\partial J}{\partial w} = \frac{2}{N} \sum_{i=1}^{N} x_i (\hat{y}_i - y_i), \qquad \frac{\partial J}{\partial b} = \frac{2}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)$$

$$w := w - \alpha \frac{\partial J}{\partial w}, \qquad b := b - \alpha \frac{\partial J}{\partial b}$$

---

## Project Structure

```text
rocket-fuel-predictor/
├── data_generator.py      # Generates synthetic rocket telemetry with Gaussian sensor noise
├── model.py               # LinearRegression class implemented from scratch with NumPy
├── main.py                # End-to-end training pipeline, evaluation report, and visualization
├── training_results.png   # Generated regression fit and training loss curve
├── requirements.txt       # Project dependencies
├── .gitignore             # Ignored files and virtual environment directory
└── README.md              # Project documentation
```

## Getting Started

### 1. Clone the repository
    git clone https://github.com/sebastianzachara/rocket-fuel-predictor.git
    cd rocket-fuel-predictor

### 2. Set up a virtual environment and install dependencies
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

### 3. Run the training pipeline
    python main.py

---

## Results

Running `main.py` trains the model for `100,000` epochs (`learning_rate = 0.0001`) on `100` simulated launches with ground-truth parameters $w = 17.5$ and $b = 518.0$, producing a console evaluation report and saving the training plots:

![Training Results](training_results.png)

* **Left:** Fitted linear regression line overlaid on noisy rocket telemetry data.
* **Right:** Progression of MSE loss across training epochs (logarithmic scale).

---

## Future Improvements

* Implement **Feature Scaling (Standardization)** to accelerate convergence and reduce required training epochs.
* Extend the engine to **Multivariate Linear Regression** (incorporating additional telemetry features such as engine thrust, atmospheric drag, and target orbit altitude).
* Add a **Train / Test split** and $R^2$ score evaluation metric.