import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from data_preprocessing import get_data_for_autoencoder

class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super(Autoencoder, self).__init__()
        # Encoder: input_dim -> 32 -> 8
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 8)
        )
        # Decoder: 8 -> 32 -> input_dim
        self.decoder = nn.Sequential(
            nn.Linear(8, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
        
    def encode(self, x):
        return self.encoder(x) 

def run_autoencoder_baseline():
    print("Running Autoencoder Baseline...")
    X_train_df, X_test_df, input_dim = get_data_for_autoencoder()
    
    print(f"X_train shape: {X_train_df.shape}")
    print(f"X_test shape: {X_test_df.shape}")
    print(f"Input dimension: {input_dim}")
    
    # Convert to numpy then to torch FloatTensor
    X_train_np = X_train_df.values if hasattr(X_train_df, 'values') else np.array(X_train_df)
    X_test_np = X_test_df.values if hasattr(X_test_df, 'values') else np.array(X_test_df)
    
    X_train_tensor = torch.FloatTensor(X_train_np)
    X_test_tensor = torch.FloatTensor(X_test_np)
    
    # Create DataLoader
    batch_size = 256
    train_dataset = TensorDataset(X_train_tensor, X_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    device = torch.device('cpu')
    model = Autoencoder(input_dim).to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    epochs = 50
    
    model.train()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for batch_x, _ in train_loader:
            batch_x = batch_x.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_x)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * batch_x.size(0)
            
        epoch_loss /= len(train_dataset)
        
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch [{epoch}/{epochs}], Loss: {epoch_loss:.6f}")
            
    # Evaluation
    model.eval()
    X_test_tensor = X_test_tensor.to(device)
    with torch.no_grad():
        test_outputs = model(X_test_tensor)
        test_loss = criterion(test_outputs, X_test_tensor)
        
        # Extract embeddings
        embeddings = model.encode(X_test_tensor).cpu().numpy()
        
    print(f"Final Test Reconstruction MSE: {test_loss.item():.6f}")
    print(f"Bottleneck embeddings shape: {embeddings.shape}")
    
    # Save artifacts
    os.makedirs('artifacts', exist_ok=True)
    torch.save(model.state_dict(), 'artifacts/autoencoder_weights.pt')
    np.save('artifacts/autoencoder_embeddings.npy', embeddings)
    
    print("-" * 40)

if __name__ == "__main__":
    run_autoencoder_baseline()
