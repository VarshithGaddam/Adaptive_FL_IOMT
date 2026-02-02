import torch
import numpy as np
from torchvision import transforms
from medical_cnn import MedicalCNN

# 1. LOAD THE TRAINED MODELS
# We assume you have saved your global weights or have them in memory
def load_trained_model(modality='image'):
    if modality == 'image':
        model = MedicalCNN(input_channels=3, num_classes=10, is_sensor=False)
    else:
        model = MedicalCNN(input_channels=1, num_classes=6, is_sensor=True)
    
    model.eval() # Set to evaluation mode
    return model

# 2. INFERENCE FOR IMAGES (PathMNIST)
def predict_image(model, image_tensor):
    """
    Input: A single 28x28 RGB image tensor
    Output: The predicted medical category
    """
    categories = ['adipose', 'background', 'debris', 'lymphocytes', 'mucus', 'smooth muscle', 'normal', 'target', 'other']
    
    with torch.no_grad():
        output = model(image_tensor.unsqueeze(0)) # Add batch dimension
        prediction = torch.argmax(output, dim=1).item()
    
    return categories[prediction] if prediction < len(categories) else "Unknown"

# 3. INFERENCE FOR SENSORS (UCI HAR)
def predict_activity(model, sensor_data):
    """
    Input: A single 561-feature vector
    Output: The predicted physical activity
    """
    activities = ['Walking', 'Walking_Upstairs', 'Walking_Downstairs', 'Sitting', 'Standing', 'Laying']
    
    # Ensure data is a tensor of shape [1, 1, 561]
    if isinstance(sensor_data, np.ndarray):
        sensor_data = torch.from_numpy(sensor_data).float()
    
    with torch.no_grad():
        output = model(sensor_data.view(1, 1, 561))
        prediction = torch.argmax(output, dim=1).item()
        
    return activities[prediction]

# --- EXAMPLE OF REAL INPUT TEST ---
if __name__ == "__main__":
    # Test Image Inference
    img_model = load_trained_model('image')
    fake_image = torch.randn(3, 28, 28) # Simulating one real image input
    print(f"Medical Image Diagnosis: {predict_image(img_model, fake_image)}")

    # Test Sensor Inference
    sns_model = load_trained_model('sensor')
    fake_sensor = np.random.rand(561) # Simulating one real sensor reading
    print(f"Detected Patient Activity: {predict_activity(sns_model, fake_sensor)}")