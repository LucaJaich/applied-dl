import torch
from torch.distributions import Normal
from torch.utils.data import TensorDataset, DataLoader
from laplace import Laplace


def _prepare_loaders(data, BATCH_SIZE=256):
    X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor = data
    
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return (train_loader, test_loader)

def eval_model(la_model, test_loader, name="Laplace"):
    lppd = 0.0
    sse = 0.0
    num_samples = 0
    with torch.no_grad():
        for X, y in test_loader:
            f_mu, f_var = la_model(X, pred_type="glm")
            y_var = f_var + la_model.sigma_noise.pow(2)
            y_std = y_var.sqrt()
            
            dist = Normal(f_mu, y_std)
            log_prob = dist.log_prob(y)
            
            lppd += log_prob.sum().item()
            sse += ((f_mu - y)**2).sum().item()
            num_samples += len(y)
            
    mean_lppd = lppd / num_samples
    rmse = (sse / num_samples) ** 0.5
    print(f"[{name}] Mean LPPD: {mean_lppd:.4f} | RMSE: {rmse:.4f}")
    return mean_lppd, rmse

def laplace_model(data, model, adamw=False):
    train_loader, test_loader = _prepare_loaders(data)

    la = Laplace(model, "regression",
                subset_of_weights="last_layer",
                hessian_structure="diag")
    la.fit(train_loader)
    
    if adamw:
        if not hasattr(model, 'optimizer') or model.optimizer is None:
            print("Warning: Model does not have an attached optimizer. Cannot use AdamW second momentum.")
        else:
            opt_state = model.optimizer.state
            if model.output_layer.weight in opt_state:
                print("Original H: ", la.H)
                print("Original H shape: ", la.H.shape)
                w_exp_avg_sq = opt_state[model.output_layer.weight]['exp_avg_sq'].flatten()
                b_exp_avg_sq = opt_state[model.output_layer.bias]['exp_avg_sq'].flatten()
                
                new_H = torch.cat([w_exp_avg_sq, b_exp_avg_sq])
                print("New H (AdamW's second momentum): ", new_H)
                print("New H shape: ", new_H.shape)
                la.H = new_H
            else:
                print("Warning: Last layer parameters not found in optimizer state.")

    la.optimize_prior_precision(
        method="gridsearch",
        pred_type="glm",
        val_loader=test_loader
    )
    name = "Laplace (AdamW Hessian)" if adamw else "Laplace (Standard Hessian)"
    mean_lppd, rmse = eval_model(la, test_loader, name=name)
    return la, mean_lppd
