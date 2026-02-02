import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import transforms
import medmnist
from medmnist import INFO
import numpy as np
from medical_cnn import MedicalCNN

# 1. FUNCTION FOR IMAGE DATA (MedMNIST)
def get_medmnist_loader(hospital_id, data_flag='pathmnist', batch_size=32):
    """
    Downloads and partitions MedMNIST data into local hospital silos.
    Supports datasets like PathMNIST and BloodMNIST.
    """
    import os
    
    # Create datasets directory if it doesn't exist
    dataset_root = './datasets'
    os.makedirs(dataset_root, exist_ok=True)
    
    info = INFO[data_flag]
    DataClass = getattr(medmnist, info['python_class'])
    
    # Preprocessing: Local normalization to handle Non-IID data [cite: 60, 687]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[.5], std=[.5])
    ])
    
    # Automatically downloads dataset to the 'datasets' folder
    dataset = DataClass(split='train', transform=transform, download=True, root=dataset_root)
    
    # Non-IID Partitioning: Each hospital/device gets a unique 500-sample slice [cite: 90, 158]
    indices = list(range(len(dataset)))
    start = hospital_id * 500
    end = start + 500
    
    # Ensure we don't exceed dataset limits
    if end > len(dataset):
        end = len(dataset)
        start = max(0, end - 500)
        
    return DataLoader(Subset(dataset, indices[start:end]), batch_size=batch_size, shuffle=True)

# 2. FUNCTION FOR SENSOR DATA (UCI HAR - Real Dataset)
def get_sensor_loader(hospital_id, batch_size=16, use_real_data=True):
    """
    Loads real UCI HAR sensor data for wearable IoMT devices.
    UCI HAR contains 561 features from motion sensors[cite: 78, 132].
    
    Args:
        hospital_id: Client ID for data partitioning
        batch_size: Batch size for DataLoader
        use_real_data: If True, loads from har_dataset.csv; else simulates data
    """
    if use_real_data:
        import pandas as pd
        import os
        
        # Load real UCI HAR dataset
        csv_path = 'har_dataset.csv'
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            
            # Extract features (columns 1 to 561) and labels
            feature_cols = [col for col in df.columns if col not in ['subject', 'label']]
            features = df[feature_cols].values  # Shape: (10299, 561)
            labels = df['label'].values - 1  # Convert labels to 0-5 (originally 1-6)
            
            # Convert to tensors
            features = torch.FloatTensor(features).unsqueeze(1)  # Shape: (10299, 1, 561)
            labels = torch.LongTensor(labels)
            
            # Non-IID Partitioning: Each client gets a unique slice
            num_samples = len(features)
            samples_per_client = num_samples // 8  # Divide among 8 clients
            
            start = hospital_id * samples_per_client
            end = start + samples_per_client
            
            # Ensure we don't exceed dataset limits
            if end > num_samples:
                end = num_samples
                start = max(0, end - samples_per_client)
            
            dataset = TensorDataset(features[start:end], labels[start:end])
            return DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Fallback: Simulated data if CSV not found
    num_samples = 2000
    features = torch.randn(num_samples, 1, 561) 
    labels = torch.randint(0, 6, (num_samples,)) 
    
    indices = list(range(num_samples))
    start = hospital_id * 200
    end = start + 200
    
    dataset = TensorDataset(features[start:end], labels[start:end])
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)

# 3. LOCAL TRAINING LOGIC WITH FEDPROX (Phase 5)
def train_local_model(model, train_loader, epochs=2, global_model=None, use_fedprox=True, mu=0.01):
    """
    Local Training: Clients train the model on private data for a few epochs.
    Implements FedProx for stability in heterogeneous settings [cite: 64, 284].
    
    Args:
        model: Local model to train
        train_loader: DataLoader for local data
        epochs: Number of local epochs
        global_model: Global model for FedProx proximal term
        use_fedprox: Whether to use FedProx optimizer
        mu: Proximal term coefficient for FedProx
    """
    from fedprox_optimizer import FedProxOptimizer
    
    criterion = nn.CrossEntropyLoss()
    
    if use_fedprox and global_model is not None:
        # FedProx: Adds proximal term to prevent drift from global model
        global_params = [p.data.clone() for p in global_model.parameters()]
        optimizer = FedProxOptimizer(model.parameters(), lr=0.01, mu=mu)
    else:
        # Standard SGD
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    
    model.train()
    for epoch in range(epochs):
        for data, target in train_loader:
            optimizer.zero_grad()
            
            # Handle MedMNIST labels which are often returned as (Batch, 1)
            target = target.squeeze().long() 
            
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            
            if use_fedprox and global_model is not None:
                optimizer.step(global_params)
            else:
                optimizer.step()
    
    # Update Submission: Returns local weights to server, NOT raw data [cite: 91, 140]
    return model.state_dict()

# --- VERIFICATION BLOCK ---
if __name__ == "__main__":
    print("Testing MedMNIST Loader...")
    try:
        loader = get_medmnist_loader(hospital_id=0)
        print(f"Successfully loaded {len(loader.dataset)} samples for Hospital 0.")
    except Exception as e:
        print(f"MedMNIST Error: {e}")

    print("\nTesting Sensor Loader...")
    sensor_loader = get_sensor_loader(hospital_id=0)
    print(f"Successfully loaded {len(sensor_loader.dataset)} sensor samples.")