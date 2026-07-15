import sys
import os
import torch
import json

# Add the project root to the python path so we can import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from adamw import freq_model
from utils import generate_complex_1d_data
from la import laplace_model

# Import plotting functions from local plots.py
from experiments.exp2_batch_size_complex.plots import plot_log_scatter, plot_subplots, plot_predictive_curves

def run():
    # Load configuration
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    config_path = os.path.join(project_root, "config.json")
    with open(config_path, "r") as f:
        config = json.load(f)
    
    model_output_dir_name = config.get("model_output_dir", "output")
    plots_output_dir_name = config.get("plots_output_dir", "charts")

    # Generate synthetic complex 1D dataset
    data = generate_complex_1d_data()
    X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor = data

    batch_sizes = [None, 256, 128, 64, 32]
    # Define a high-quality color palette for the batch sizes
    colors = {
        None: '#3A86FF',   # Vibrant Blue
        256: '#8338EC',    # Purple
        128: '#FF006E',    # Pink
        64: '#FB5607',     # Orange
        32: '#FFB703'      # Gold
    }

    results = {}

    for bs in batch_sizes:
        bs_label = "Full Batch" if bs is None else f"Batch Size {bs}"
        print(f"\n=========================================")
        print(f"Processing: {bs_label}")
        print(f"=========================================")
        
        # Train/load frequentist model
        output_dir = os.path.join(current_dir, model_output_dir_name)
        model = freq_model(data, batch_size=bs, output_dir=output_dir)
        
        # Fit Laplace models and get LPPDs
        la_model_standard, lppd_std = laplace_model(data, model, adamw=False)
        la_model_adamw, lppd_adamw = laplace_model(data, model, adamw=True)
        
        # Compute predictive variances and means
        with torch.no_grad():
            f_mu_standard, f_var_standard = la_model_standard(X_test_tensor, pred_type="glm")
            f_mu_adamw, f_var_adamw = la_model_adamw(X_test_tensor, pred_type="glm")
            
        var_std_np = f_var_standard.flatten().numpy().tolist()
        var_adamw_np = f_var_adamw.flatten().numpy().tolist()
        
        results[bs] = {
            'std': var_std_np,
            'adamw': var_adamw_np,
            'mu_std': f_mu_standard.flatten().numpy().tolist(),
            'mu_adamw': f_mu_adamw.flatten().numpy().tolist(),
            'lppd_std': lppd_std,
            'lppd_adamw': lppd_adamw
        }

    # Run plotting
    plot_log_scatter(results, batch_sizes, colors, plots_output_dir_name)
    plot_subplots(results, batch_sizes, colors, plots_output_dir_name)
    plot_predictive_curves(results, batch_sizes, colors, data, plots_output_dir_name)

if __name__ == "__main__":
    run()
