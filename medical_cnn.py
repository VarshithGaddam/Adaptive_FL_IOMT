import torch
import torch.nn as nn

# Open medical_cnn.py and change this line (usually line 8):
class MedicalCNN(nn.Module):
    def __init__(self, input_channels=3, num_classes=10, is_sensor=False): # Changed 1 to 3
        """
        Hierarchical Model Architecture for IoMT.
        
        Args:
            input_channels: 1 for grayscale MedMNIST or 1 for UCI HAR signals.
            num_classes: Number of diagnostic categories.
            is_sensor: Toggle between 2D CNN (Images) and 1D CNN (Sensors).
        """
        super(MedicalCNN, self).__init__()
        self.is_sensor = is_sensor
        
        if not is_sensor:
            # --- 2D ARCHITECTURE FOR MEDICAL IMAGING (MedMNIST) ---
            # GLOBAL BACKBONE: Shared universal medical knowledge 
            self.backbone = nn.Sequential(
                nn.Conv2d(input_channels, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2)
            )
            
            # LOCAL HEAD: Personalized decision layer for local silos 
            self.local_head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(32 * 7 * 7, 128),
                nn.ReLU(),
                nn.Linear(128, num_classes)
            )
        else:
            # --- 1D ARCHITECTURE FOR IoMT SENSORS (UCI HAR) ---
            # GLOBAL BACKBONE: Shared pattern recognition for sensor signals [cite: 132]
            self.backbone = nn.Sequential(
                nn.Conv1d(input_channels, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(64, 128, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(16) # Ensures fixed output size regardless of input length
            )
            
            # LOCAL HEAD: Personalization for specific patient activity profiles [cite: 126, 173]
            self.local_head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * 16, 128),
                nn.ReLU(),
                nn.Linear(128, num_classes)
            )

    def forward(self, x):
        """
        Forward pass through the hierarchical network.
        """
        # Step 1: Universal feature extraction through the Backbone
        features = self.backbone(x)
        
        # Step 2: Personalized classification through the Local Head
        output = self.local_head(features)
        return output

# --- QUICK VERIFICATION CODE ---
if __name__ == "__main__":
    # Test Image Model
    img_model = MedicalCNN(is_sensor=False)
    test_img = torch.randn(1, 1, 28, 28) # Simulated MedMNIST image
    print(f"Image Model Output Shape: {img_model(test_img).shape}")

    # Test Sensor Model
    sensor_model = MedicalCNN(is_sensor=True, num_classes=6)
    test_signal = torch.randn(1, 1, 561) # Simulated UCI HAR signal (561 features)
    print(f"Sensor Model Output Shape: {sensor_model(test_signal).shape}")