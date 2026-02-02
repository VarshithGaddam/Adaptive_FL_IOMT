"""
Standalone Grad-CAM Demo for Medical Image Explainability
Demonstrates how to use Grad-CAM to explain CNN predictions on medical images
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from medical_cnn import MedicalCNN
from local_train import get_medmnist_loader
from gradcam_explainer import GradCAMExplainer, get_target_layer_for_model

def demo_gradcam_medical_imaging():
    """
    Complete demo of Grad-CAM explainability for medical imaging.
    """
    print("=" * 70)
    print("GRAD-CAM EXPLAINABILITY DEMO FOR MEDICAL IMAGING")
    print("=" * 70)
    
    # Step 1: Load model
    print("\n[Step 1] Loading Medical CNN Model...")
    model = MedicalCNN(input_channels=3, num_classes=10, is_sensor=False)
    model.eval()
    print("✓ Model loaded")
    
    # Step 2: Get sample medical images
    print("\n[Step 2] Loading Sample Medical Images...")
    try:
        test_loader = get_medmnist_loader(hospital_id=0, batch_size=4)
        test_data, test_labels = next(iter(test_loader))
        print(f"✓ Loaded {test_data.shape[0]} sample images")
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return
    
    # Step 3: Initialize Grad-CAM
    print("\n[Step 3] Initializing Grad-CAM Explainer...")
    target_layer = get_target_layer_for_model(model, is_sensor=False)
    print(f"  Target layer: {target_layer}")
    explainer = GradCAMExplainer(model, target_layer)
    print("✓ Grad-CAM initialized")
    
    # Step 4: Generate explanations for multiple images
    print("\n[Step 4] Generating Grad-CAM Explanations...")
    
    class_names = [
        'Adipose', 'Background', 'Debris', 'Lymphocytes', 'Mucus',
        'Smooth Muscle', 'Normal', 'Target', 'Other', 'Unknown'
    ]
    
    num_samples = min(4, test_data.shape[0])
    fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4 * num_samples))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for idx in range(num_samples):
        sample_image = test_data[idx:idx+1]
        true_label = test_labels[idx].item()
        
        # Get prediction
        with torch.no_grad():
            output = model(sample_image)
            pred_class = output.argmax(dim=1).item()
            confidence = torch.softmax(output, dim=1)[0, pred_class].item()
        
        # Generate Grad-CAM
        cam = explainer.generate_cam(sample_image, target_class=pred_class)
        
        # Prepare image for visualization
        img_np = sample_image.squeeze().permute(1, 2, 0).numpy()
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())
        img_np = (img_np * 255).astype(np.uint8)
        
        # Overlay
        overlayed = explainer.visualize_cam(img_np, cam, alpha=0.5)
        
        # Plot
        axes[idx, 0].imshow(img_np)
        axes[idx, 0].set_title(f'Original Image\nTrue: {class_names[true_label]}', fontsize=10)
        axes[idx, 0].axis('off')
        
        axes[idx, 1].imshow(cam, cmap='jet')
        axes[idx, 1].set_title('Grad-CAM Heatmap', fontsize=10)
        axes[idx, 1].axis('off')
        
        axes[idx, 2].imshow(overlayed)
        axes[idx, 2].set_title(f'Overlay\nPred: {class_names[pred_class]}', fontsize=10)
        axes[idx, 2].axis('off')
        
        # Confidence bar
        axes[idx, 3].barh(range(len(class_names)), 
                         torch.softmax(output, dim=1)[0].detach().numpy(),
                         color=['green' if i == pred_class else 'lightgray' for i in range(len(class_names))])
        axes[idx, 3].set_yticks(range(len(class_names)))
        axes[idx, 3].set_yticklabels(class_names, fontsize=8)
        axes[idx, 3].set_xlabel('Confidence', fontsize=9)
        axes[idx, 3].set_title(f'Prediction Confidence\n{confidence:.2%}', fontsize=10)
        axes[idx, 3].set_xlim(0, 1)
        
        print(f"  Sample {idx+1}: True={class_names[true_label]}, "
              f"Pred={class_names[pred_class]}, Conf={confidence:.2%}")
    
    plt.tight_layout()
    plt.savefig('gradcam_demo_results.png', dpi=150, bbox_inches='tight')
    print("\n✓ Visualization saved as 'gradcam_demo_results.png'")
    
    # Step 5: Analyze important regions
    print("\n[Step 5] Analyzing Important Regions...")
    sample_cam = explainer.generate_cam(test_data[0:1])
    
    # Find top activation regions
    threshold = 0.7
    important_pixels = (sample_cam > threshold).sum()
    total_pixels = sample_cam.size
    coverage = (important_pixels / total_pixels) * 100
    
    print(f"  Important region coverage: {coverage:.2f}%")
    print(f"  Max activation: {sample_cam.max():.4f}")
    print(f"  Mean activation: {sample_cam.mean():.4f}")
    
    # Step 6: Summary
    print("\n" + "=" * 70)
    print("GRAD-CAM DEMO COMPLETE")
    print("=" * 70)
    print("\n✓ Generated explanations for medical image predictions")
    print("✓ Visualized important regions for diagnosis")
    print("✓ Provided confidence scores for transparency")
    print("\n[INFO] Displaying plots... (Close window to exit)")
    
    plt.show()


def demo_gradcam_comparison():
    """
    Compare Grad-CAM explanations for correct vs incorrect predictions.
    """
    print("\n" + "=" * 70)
    print("GRAD-CAM COMPARISON: CORRECT VS INCORRECT PREDICTIONS")
    print("=" * 70)
    
    model = MedicalCNN(input_channels=3, num_classes=10, is_sensor=False)
    model.eval()
    
    test_loader = get_medmnist_loader(hospital_id=0, batch_size=20)
    test_data, test_labels = next(iter(test_loader))
    
    # Find correct and incorrect predictions
    with torch.no_grad():
        outputs = model(test_data)
        predictions = outputs.argmax(dim=1)
    
    correct_mask = (predictions == test_labels.squeeze())
    correct_indices = torch.where(correct_mask)[0]
    incorrect_indices = torch.where(~correct_mask)[0]
    
    if len(correct_indices) == 0 or len(incorrect_indices) == 0:
        print("⚠️  Not enough samples for comparison")
        return
    
    # Initialize Grad-CAM
    target_layer = get_target_layer_for_model(model, is_sensor=False)
    explainer = GradCAMExplainer(model, target_layer)
    
    # Compare
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Correct prediction
    correct_idx = correct_indices[0].item()
    correct_img = test_data[correct_idx:correct_idx+1]
    correct_cam = explainer.generate_cam(correct_img)
    
    img_np = correct_img.squeeze().permute(1, 2, 0).numpy()
    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())
    img_np = (img_np * 255).astype(np.uint8)
    
    axes[0, 0].imshow(img_np)
    axes[0, 0].set_title('Correct Prediction\nOriginal', fontsize=12, color='green')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(correct_cam, cmap='jet')
    axes[0, 1].set_title('Grad-CAM Heatmap', fontsize=12)
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(explainer.visualize_cam(img_np, correct_cam))
    axes[0, 2].set_title('Overlay', fontsize=12)
    axes[0, 2].axis('off')
    
    # Incorrect prediction
    incorrect_idx = incorrect_indices[0].item()
    incorrect_img = test_data[incorrect_idx:incorrect_idx+1]
    incorrect_cam = explainer.generate_cam(incorrect_img)
    
    img_np2 = incorrect_img.squeeze().permute(1, 2, 0).numpy()
    img_np2 = (img_np2 - img_np2.min()) / (img_np2.max() - img_np2.min())
    img_np2 = (img_np2 * 255).astype(np.uint8)
    
    axes[1, 0].imshow(img_np2)
    axes[1, 0].set_title('Incorrect Prediction\nOriginal', fontsize=12, color='red')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(incorrect_cam, cmap='jet')
    axes[1, 1].set_title('Grad-CAM Heatmap', fontsize=12)
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(explainer.visualize_cam(img_np2, incorrect_cam))
    axes[1, 2].set_title('Overlay', fontsize=12)
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('gradcam_comparison.png', dpi=150, bbox_inches='tight')
    print("\n✓ Comparison saved as 'gradcam_comparison.png'")
    plt.show()


if __name__ == "__main__":
    # Run main demo
    demo_gradcam_medical_imaging()
    
    # Run comparison demo
    try:
        demo_gradcam_comparison()
    except Exception as e:
        print(f"\n⚠️  Comparison demo skipped: {e}")
