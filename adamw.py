import torch
import torch.nn as nn
import torch.optim as optim
import os
from torch.utils.data import TensorDataset, DataLoader

class SingleHiddenLayerNet(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        # First layer (Input -> Hidden)
        self.hidden_layer = nn.Linear(input_size, hidden_size)
        self.activation = nn.ReLU() # Non-linear activation function
        # Second layer (Hidden -> Output)
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.hidden_layer(x)
        x = self.activation(x)
        x = self.output_layer(x)
        return x

def _eval(model, data, criterion):
    X_train, y_train, X_test, y_test = data
    model.eval() # Put model in evaluation mode
    with torch.no_grad(): # Turn off gradient tracking for testing
        test_predictions = model(X_test)
        test_loss = criterion(test_predictions, y_test)
        print(f'\nFinal Test Loss (MSE): {test_loss.item():.4f}')


def train(model, epochs, data, criterion, optimizer, batch_size=None):
    X_train, y_train, X_test, y_test = data
    
    if batch_size is None or batch_size >= len(X_train):
        print("Starting Full Batch Training...")
        for epoch in range(epochs):
            model.train()
            predictions = model(X_train)
            loss = criterion(predictions, y_train)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            if (epoch + 1) % 40 == 0:
                print(f'Epoch [{epoch+1}/{epochs}] | Training Loss (MSE): {loss.item():.4f}')
    else:
        print(f"Starting Mini-batch Training (Batch Size: {batch_size})...")
        dataset = TensorDataset(X_train, y_train)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        for epoch in range(epochs):
            model.train()
            epoch_loss = 0.0
            for batch_x, batch_y in loader:
                predictions = model(batch_x)
                loss = criterion(predictions, batch_y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(batch_x)
            epoch_loss /= len(X_train)
            
            if (epoch + 1) % 40 == 0:
                print(f'Epoch [{epoch+1}/{epochs}] | Training Loss (MSE): {epoch_loss:.4f}')

def save_model(model, optimizer, path):
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }
    torch.save(checkpoint, path)
    print(f"Model saved to {path}")
    
def freq_model(data, batch_size=None, output_dir="output"):
   input_size = data[0].shape[1]
   bs_name = "full" if batch_size is None else str(batch_size)
   model_path = os.path.join(output_dir, f"freq_model_{input_size}d_bs{bs_name}.pth")
   model = SingleHiddenLayerNet(input_size=input_size, hidden_size=64)
   criterion = nn.MSELoss() # Mean Squared Error is standard for regression

   if os.path.exists(model_path):
       print(f"Loading existing model from {model_path}...")
       checkpoint = torch.load(model_path)
       if 'model_state_dict' in checkpoint:
           model.load_state_dict(checkpoint['model_state_dict'])
           optimizer = optim.AdamW(model.parameters(), lr=0.01)
           optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
           model.optimizer = optimizer
       else:
           model.load_state_dict(checkpoint)
           model.optimizer = None
       _eval(model, data, criterion)
       return model
        
   optimizer = optim.AdamW(model.parameters(), lr=0.01)
   epochs = 500
   train(model, epochs, data, criterion, optimizer, batch_size=batch_size)
   _eval(model, data, criterion)
   
   os.makedirs(os.path.dirname(model_path), exist_ok=True)
   model.optimizer = optimizer
   save_model(model, optimizer, model_path)
   
   return model
