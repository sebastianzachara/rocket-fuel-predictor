Racja, wewnętrzne bloki z trzema backtickami (````text`) przedwcześnie zamknęły główny blok Markdowna i reszta tekstu wylała się poza kod. Poniżej masz cały `README.md` poprawnie zamknięty w jednym bloku (z czterema backtickami na zewnątrz):

```markdown
# Rocket Fuel Predictor — Linear Regression from Scratch

A simple, from-scratch implementation of a **Linear Regression** model trained via **Batch Gradient Descent** using pure Python and NumPy (without high-level ML libraries such as `scikit-learn`).

In a **Space Software** scenario, the model learns to estimate the total propellant required for a rocket launch based on payload mass, using synthetic telemetry modeled after SpaceX Falcon 9 parameters.

---

## Mathematical Formulation

The model approximates the linear relationship between payload mass $x$ and fuel consumption $\hat{y}$:

$$\hat{y} = w \cdot x + b$$

Where:
- $x$ — payload mass in metric tons
- $w$ — fuel-to-payload weight coefficient (tons of fuel per ton of payload)
- $b$ — base fuel required to lift the empty launch vehicle (bias)

### Feature Scaling (Z-Score Standardization)
To accelerate gradient descent convergence, input features are standardized using the mean $\mu$ and standard deviation $\sigma$ computed strictly on the training set (to prevent data leakage):

$$x_{\text{scaled}} = \frac{x - \mu}{\sigma}$$

### Cost Function (MSE)
Model performance is evaluated using the **Mean Squared Error (MSE)**:

$$J(w, b) = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2$$

### Evaluation Metric ($R^2$ Score)
Goodness of fit on unseen test data is measured using the **coefficient of determination ($R^2$)**:

$$R^2 = 1 - \frac{\sum_{i=1}^{N} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{N} (y_i - \bar{y})^2}$$

### Gradient Descent Optimization
Parameters $w$ and $b$ are updated iteratively in the opposite direction of the cost function's partial derivatives:

$$\frac{\partial J}{\partial w} = \frac{2}{N} \sum_{i=1}^{N} x_i (\hat{y}_i - y_i), \qquad \frac{\partial J}{\partial b} = \frac{2}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)$$

$$w := w - \alpha \frac{\partial J}{\partial w}, \qquad b := b - \alpha \frac{\partial J}{\partial b}$$

---

## Project Structure

```text
rocket-fuel-predictor/
├── data_generator.py      # Generates synthetic rocket telemetry with Gaussian sensor noise
├── preprocessing.py       # Train/test split and training-set scaler parameter calculation
├── model.py               # LinearRegression class implemented from scratch with NumPy
├── main.py                # End-to-end training pipeline, evaluation report, and visualization
├── training_results.png   # Generated 2x2 diagnostic plots (fit, loss curve, data splits)
├── requirements.txt       # Project dependencies
├── .gitignore             # Ignored files and virtual environment directory
└── README.md              # Project documentation
```

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/sebastianzachara/rocket-fuel-predictor.git
cd rocket-fuel-predictor
```

### 2. Set up a virtual environment and install dependencies
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Run the training pipeline
```bash
python main.py
```

---

## Results

Running `main.py` splits the `100` simulated launches into an **80% training set** and a **20% test set**, applies Z-score standardization fitted on the training set, and trains the model for `1,000` epochs (`learning_rate = 0.01`).

With feature scaling enabled, the model converges in ~300 epochs (down from 100,000 previously):

```text
=======================================================
       ROCKET FUEL PREDICTOR - TRAINING REPORT
=======================================================
True Parameters (Falcon 9):  w = 17.50, b = 518.00
Learned Parameters:          w = 17.41, b = 522.29
Final MSE Loss:              172.30
Test MSE Loss:               219.58
Test R² Score:               0.9989
-------------------------------------------------------
Test Prediction (50.0t payload): 1392.64 tons of fuel
=======================================================
```

*(Learned parameters are converted back from standardized units to the original Falcon 9 scale.)*

![Training Results](training_results.png)

- **Top-left:** Fitted linear regression line overlaid on both training and testing telemetry data.
- **Top-right:** Progression of training MSE loss across epochs (logarithmic scale).
- **Bottom-left:** Distribution of the training split (80%).
- **Bottom-right:** Distribution of the test split (20%).

---

## Future Improvements

- Extend the engine to **Multivariate Linear Regression** using vectorized matrix operations (incorporating additional telemetry features such as engine thrust, atmospheric drag, and target orbit altitude).
- Add a command-line interface (`argparse`) for configuring hyperparameters and running custom predictions from the terminal.
- Add model persistence (`save()` / `load()`) to reuse trained parameters without retraining.

```