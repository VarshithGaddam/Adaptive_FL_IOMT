import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from medical_cnn import MedicalCNN

# 1. LOAD THE TRAINED MODELS
def get_model(modality='image'):
    if modality == 'image':
        model = MedicalCNN(input_channels=3, num_classes=10, is_sensor=False)
    else:
        model = MedicalCNN(input_channels=1, num_classes=6, is_sensor=True)
    model.eval()
    return model

# 2. TEST A REAL IMAGE (PathMNIST)
def test_single_image(model, image_path):
    """
    Takes a local image file, resizes it, and predicts the tissue type.
    """
    # Standard MedMNIST preprocessing
    preprocess = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[.5], std=[.5])
    ])
    
    img = Image.open(image_path).convert('RGB')
    input_tensor = preprocess(img).unsqueeze(0) # Add batch dimension
    
    categories = ['Adipose', 'Background', 'Debris', 'Lymphocytes', 'Mucus', 'Smooth Muscle', 'Normal', 'Target', 'Other']
    
    with torch.no_grad():
        output = model(input_tensor)
        idx = torch.argmax(output, dim=1).item()
    
    print(f"\n[IMAGE RESULT] File: {image_path}")
    print(f"Predicted Diagnosis: {categories[idx] if idx < len(categories) else 'Unknown'}")

# 3. TEST A REAL SENSOR SAMPLE (UCI HAR)
def test_single_wearable(model, data_vector):
    """
    Takes a 561-feature vector (one row of sensor data) and predicts activity.
    """
    activities = ['Walking', 'Walking_Upstairs', 'Walking_Downstairs', 'Sitting', 'Standing', 'Laying']
    
    # Ensure data is a tensor [1, 1, 561]
    sensor_input = torch.tensor(data_vector).float().view(1, 1, 561)
    
    with torch.no_grad():
        output = model(sensor_input)
        idx = torch.argmax(output, dim=1).item()
    
    print(f"\n[SENSOR RESULT] Data Source: Manual Vector Input")
    print(f"Detected Activity: {activities[idx]}")

# --- EXECUTION BLOCK ---
if __name__ == "__main__":
    # Example 1: Testing an Image
    # (Ensure you have a sample image in your folder named 'test_cell.png')
    img_model = get_model('image')
    try:
        test_single_image(img_model, "test_cell.png")
    except FileNotFoundError:
        print("[SKIP] No 'test_cell.png' found for image test.")

    # Example 2: Testing a Wearable Sensor Sample
    # Simulating a single row from the UCI HAR dataset (561 features)
    sns_model = get_model('sensor')
    sample_sensor_reading = np.random.rand(561) 
    test_single_wearable(sns_model, sample_sensor_reading)