import os
import matplotlib.pyplot as plt
import numpy as np

def plot_log_scatter(results, batch_sizes, colors, plots_dir_name):
    # Ensure charts directory exists
    current_dir = os.path.dirname(os.path.abspath(__file__))
    charts_dir = os.path.join(current_dir, plots_dir_name)
    os.makedirs(charts_dir, exist_ok=True)

    # --- PLOT 1: Overview Log-Log Scatter Plot ---
    plt.figure(figsize=(10, 8))
    all_std_vars = []
    all_adamw_vars = []

    for bs in batch_sizes:
        bs_label = "Full Batch" if bs is None else f"Batch Size {bs}"
        var_std = results[bs]['std']
        var_adamw = results[bs]['adamw']
        all_std_vars.extend(var_std)
        all_adamw_vars.extend(var_adamw)
        
        plt.scatter(var_std, var_adamw, alpha=0.6, color=colors[bs], edgecolors='k', s=35, label=bs_label)

    # Add y = x reference line
    min_val = min(min(all_std_vars), min(all_adamw_vars))
    max_val = max(max(all_std_vars), max(all_adamw_vars))
    plt.plot([min_val, max_val], [min_val, max_val], color='#4A4A4A', linestyle='--', linewidth=2, label='y = x (equal variance)')

    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Standard Laplace Variance (Log Scale)', fontsize=12)
    plt.ylabel('AdamW Laplace Variance (Log Scale)', fontsize=12)
    plt.title('Log-Log Predictive Variance Comparison\nAcross Batch Sizes', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11, loc='upper left')
    plt.grid(True, which="both", linestyle=':', alpha=0.6)
    plt.tight_layout()

    plot_path_log = os.path.join(charts_dir, "variance_comparison_log.png")
    plt.savefig(plot_path_log, dpi=300)
    plt.close()
    print(f"\nLog-log scatter plot saved to: {plot_path_log}")

def plot_subplots(results, batch_sizes, colors, plots_dir_name):
    # Ensure charts directory exists
    current_dir = os.path.dirname(os.path.abspath(__file__))
    charts_dir = os.path.join(current_dir, plots_dir_name)
    os.makedirs(charts_dir, exist_ok=True)

    # --- PLOT 2: Grid of Subplots (Linear Scale for each, with LPPD) ---
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for idx, bs in enumerate(batch_sizes):
        bs_label = "Full Batch" if bs is None else f"Batch Size {bs}"
        var_std = results[bs]['std']
        var_adamw = results[bs]['adamw']
        lppd_std = results[bs]['lppd_std']
        lppd_adamw = results[bs]['lppd_adamw']
        
        ax = axes[idx]
        ax.scatter(var_std, var_adamw, alpha=0.7, color=colors[bs], edgecolors='k', s=25)
        
        # y = x reference line for this subplot
        sub_min = min(min(var_std), min(var_adamw))
        sub_max = max(max(var_std), max(var_adamw))
        ax.plot([sub_min, sub_max], [sub_min, sub_max], color='#FF6584', linestyle='--', linewidth=1.5, label='y = x')
        
        ax.set_xlabel('Standard Variance')
        ax.set_ylabel('AdamW Variance')
        
        # Add LPPD info to subplot title
        ax.set_title(f"{bs_label}\nStd LPPD: {lppd_std:.3f} | AdamW LPPD: {lppd_adamw:.3f}", 
                     fontweight='bold', fontsize=11, color=colors[bs])
        ax.grid(True, linestyle=':', alpha=0.5)
        ax.legend(fontsize=8)

    # Hide the unused 6th subplot
    axes[5].axis('off')

    plt.suptitle('Predictive Variance Correlation & LPPD per Batch Size\n(Each panel using its own independent linear scale)', fontsize=16, fontweight='bold')
    plt.tight_layout()

    plot_path_subplots = os.path.join(charts_dir, "variance_comparison_subplots.png")
    plt.savefig(plot_path_subplots, dpi=300)
    plt.close()
    print(f"Subplot grid saved to: {plot_path_subplots}")


def plot_predictive_curves(results, batch_sizes, colors, data, plots_dir_name):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    charts_dir = os.path.join(current_dir, plots_dir_name)
    os.makedirs(charts_dir, exist_ok=True)
    
    X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor = data
    X_train = X_train_tensor.numpy().flatten()
    y_train = y_train_tensor.numpy().flatten()
    X_test = X_test_tensor.numpy().flatten()
    
    # Sort X_test for smooth curve plotting
    sort_idx = np.argsort(X_test)
    X_test_sorted = X_test[sort_idx]
    
    fig, axes = plt.subplots(len(batch_sizes), 2, figsize=(15, 4 * len(batch_sizes)))
    
    for idx, bs in enumerate(batch_sizes):
        bs_label = "Full Batch" if bs is None else f"Batch Size {bs}"
        color = colors[bs]
        
        # Standard Laplace predictions
        mu_std = np.array(results[bs]['mu_std'])[sort_idx]
        var_std = np.array(results[bs]['std'])[sort_idx]
        std_dev_std = np.sqrt(var_std)
        
        # AdamW Laplace predictions
        mu_adamw = np.array(results[bs]['mu_adamw'])[sort_idx]
        var_adamw = np.array(results[bs]['adamw'])[sort_idx]
        std_dev_adamw = np.sqrt(var_adamw)
        
        # Standard Laplace Plot
        ax_std = axes[idx, 0]
        ax_std.scatter(X_train, y_train, color='gray', s=10, alpha=0.5, label='Train Data')
        ax_std.plot(X_test_sorted, mu_std, color=color, linewidth=2, label='Mean Prediction')
        ax_std.fill_between(X_test_sorted, mu_std - 2 * std_dev_std, mu_std + 2 * std_dev_std, color=color, alpha=0.2, label='±2 Std Dev')
        ax_std.set_title(f"Standard Laplace - {bs_label}")
        ax_std.legend(fontsize=8)
        
        # AdamW Laplace Plot
        ax_adamw = axes[idx, 1]
        ax_adamw.scatter(X_train, y_train, color='gray', s=10, alpha=0.5, label='Train Data')
        ax_adamw.plot(X_test_sorted, mu_adamw, color=color, linewidth=2, label='Mean Prediction')
        ax_adamw.fill_between(X_test_sorted, mu_adamw - 2 * std_dev_adamw, mu_adamw + 2 * std_dev_adamw, color=color, alpha=0.2, label='±2 Std Dev')
        ax_adamw.set_title(f"AdamW Laplace - {bs_label}")
        ax_adamw.legend(fontsize=8)

    plt.tight_layout()
    plot_path_curves = os.path.join(charts_dir, "predictive_curves.png")
    plt.savefig(plot_path_curves, dpi=300)
    plt.close()
    print(f"Predictive curves saved to: {plot_path_curves}")
