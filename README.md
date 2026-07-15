# Investigating AdamW Momentum as a Hessian Approximation for Laplace

This project investigates the use of the AdamW optimizer's second moment (exponential moving average of squared gradients) as an approximation for the Hessian matrix when applying Laplace Approximation (LA) to neural networks.

Typically, Laplace Approximation requires computing or approximating the Hessian (e.g., using Generalized Gauss-Newton), which can be computationally expensive. Since Adam/AdamW already keeps track of the squared gradients, this repository tests how well it serves as a "free" diagonal Hessian approximation.

## Project Structure

- `main.py`: The main entry point to run all experiments.
- `adamw.py`: Defines the neural network (a simple `SingleHiddenLayerNet`) and the training loop using the AdamW optimizer. Saves the final optimizer state.
- `la.py`: Handles fitting the Laplace Approximation using the `laplace` library. It contains logic to optionally swap the standard Hessian structure with the AdamW second momentum.
- `utils.py`: Contains utility functions (e.g., generating synthetic data).
- `experiments/`: Contains modular experiments comparing standard Laplace Approximation vs. AdamW-Hessian Laplace Approximation.
  - `exp1_batch_size/`: Analyzes the impact of different batch sizes on the quality of the AdamW Hessian approximation.
  - `exp2_batch_size_complex/`: (Presumably) similar analysis on a more complex dataset.
- `config.json`: Simple configuration file mapping input and output directories (like models and charts).

## How to Run

1. Make sure you have the dependencies installed (e.g., `torch`, `laplace-torch`, etc.).
2. Run the main script to execute the experiments:

```bash
python main.py
```

3. Models are saved to an `output` directory and the generated plots/charts are saved to a `charts` directory (configurable in `config.json`).

## Experiments Overview

Currently, the primary experiment compares predictive variances and means, as well as the Log Predictive Probability Density (LPPD) between:
- **Standard Hessian Laplace**
- **AdamW Hessian Laplace**

These comparisons are evaluated across various batch sizes (Full Batch, 256, 128, 64, 32) to see if the mini-batch gradient noise affects the quality of the AdamW second moment as a valid representation of the Hessian.
