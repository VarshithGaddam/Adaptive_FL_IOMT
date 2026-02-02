import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

class GradCAMExplainer:
    """
    Grad-CAM (Gradient-weighted Class Activation Mapping) for Explainable AI
    Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks" (ICCV 2017)
    
    Provides visual explanations for CNN predictions in medical imaging.
    """
    
    def __init__(self, model, target_layer):
        """
        Args:
            model: CNN model to explain
            target_layer: Layer to compute Grad-CAM (usually last conv layer)
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks on target layer."""
        
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # Find target layer and register hooks
        for name, module in self.model.named_modules():
            if name == self.target_layer or module == self.target_layer:
                module.register_forward_hook(forward_hook)
                module.register_full_backward_hook(backward_hook)
                break
    
    def generate_cam(self, input_tensor, target_class=None):
        """
        Generate Grad-CAM heatmap for input.
        
        Args:
            input_tensor: Input image tensor [1, C, H, W]
            target_class: Target class index (uses predicted class if None)
            
        Returns:
            Grad-CAM heatmap as numpy array
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        class_score = output[0, target_class]
        class_score.backward()
        
        # Compute Grad-CAM
        gradients = self.gradients[0]  # [C, H, W]
        activations = self.activations[0]  # [C, H, W]
        
        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2), keepdim=True)  # [C, 1, 1]
        
        # Weighted combination of activation maps
        cam = (weights * activations).sum(dim=0)  # [H, W]
        
        # Apply ReLU
        cam = F.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.cpu().numpy()
    
    def visualize_cam(self, input_image, cam, alpha=0.5, colormap='jet'):
        """
        Overlay Grad-CAM heatmap on original image.
        
        Args:
            input_image: Original image as numpy array [H, W, C]
            cam: Grad-CAM heatmap [H, W]
            alpha: Transparency of overlay
            colormap: Colormap for heatmap
            
        Returns:
            Overlayed image
        """
        # Resize CAM to match input image
        h, w = input_image.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))
        
        # Apply colormap
        if colormap == 'jet':
            heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        else:
            heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_VIRIDIS)
        
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Normalize input image
        if input_image.max() <= 1.0:
            input_image = (input_image * 255).astype(np.uint8)
        
        # Overlay
        overlayed = cv2.addWeighted(input_image, 1 - alpha, heatmap, alpha, 0)
        
        return overlayed
    
    def explain_prediction(self, input_tensor, input_image, class_names=None, save_path=None):
        """
        Generate and visualize complete explanation.
        
        Args:
            input_tensor: Input tensor for model [1, C, H, W]
            input_image: Original image as numpy array [H, W, C]
            class_names: List of class names
            save_path: Path to save visualization
            
        Returns:
            Dictionary with prediction and visualization
        """
        self.model.eval()
        
        # Get prediction
        with torch.no_grad():
            output = self.model(input_tensor)
            probabilities = F.softmax(output, dim=1)[0]
            predicted_class = output.argmax(dim=1).item()
            confidence = probabilities[predicted_class].item()
        
        # Generate Grad-CAM
        cam = self.generate_cam(input_tensor, predicted_class)
        
        # Visualize
        overlayed = self.visualize_cam(input_image, cam)
        
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(input_image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Heatmap
        axes[1].imshow(cam, cmap='jet')
        axes[1].set_title('Grad-CAM Heatmap')
        axes[1].axis('off')
        
        # Overlay
        axes[2].imshow(overlayed)
        if class_names:
            title = f'Prediction: {class_names[predicted_class]}\nConfidence: {confidence:.2%}'
        else:
            title = f'Prediction: Class {predicted_class}\nConfidence: {confidence:.2%}'
        axes[2].set_title(title)
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Explanation saved to {save_path}")
        
        plt.show()
        
        return {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'cam': cam,
            'overlayed': overlayed,
            'probabilities': probabilities.cpu().numpy()
        }


def get_target_layer_for_model(model, is_sensor=False):
    """
    Helper function to identify the target layer for Grad-CAM.
    
    Args:
        model: Model to analyze
        is_sensor: Whether it's a sensor model (1D) or image model (2D)
        
    Returns:
        Target layer name or module
    """
    # For the MedicalCNN architecture, target the last conv layer in backbone
    if is_sensor:
        # For 1D sensor models, target last Conv1d
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Conv1d):
                target_layer = name
    else:
        # For 2D image models, target last Conv2d
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                target_layer = name
    
    return target_layer
