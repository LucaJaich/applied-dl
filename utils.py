from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch

def _prepare_data(dataset):
    X = dataset.data
    y = dataset.target.reshape(-1, 1) # Reshape to (N, 1) for PyTorch

    # train test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Convert NumPy arrays to PyTorch Tensors
    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

    return (X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor)

def generate_1d_data(n_samples=1000, noise=0.1):
    # Set seed for reproducibility
    torch.manual_seed(42)
    
    # Generate 1D features
    X = torch.linspace(-5, 5, n_samples).reshape(-1, 1)
    # Target: sin(x) + noise
    y = torch.sin(X) + torch.randn(X.size()) * noise

    # train test split
    X_train, X_test, y_train, y_test = train_test_split(X.numpy(), y.numpy(), test_size=0.2, random_state=42)

    # scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Convert NumPy arrays to PyTorch Tensors
    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

    return (X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor)


def generate_complex_1d_data(n_samples=1500, noise=0.15):
    # Set seed for reproducibility
    torch.manual_seed(42)
    
    # Generate 1D features
    X = torch.linspace(-8, 8, n_samples).reshape(-1, 1)
    # Target: More complex non-linear function
    # combination of sin, cos, and a quadratic trend
    y = torch.sin(2 * X) + 0.5 * torch.cos(X) + 0.1 * X**2 + torch.randn(X.size()) * noise

    # train test split
    X_train, X_test, y_train, y_test = train_test_split(X.numpy(), y.numpy(), test_size=0.2, random_state=42)

    # scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Convert NumPy arrays to PyTorch Tensors
    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

    return (X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor)
