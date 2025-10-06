#!/usr/bin/env python3
"""
HuggingFace Spaces Gradio App for ResNet-34 CIFAR-100
Interactive web interface for model inference
"""

import gradio as gr
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from model import ResNet34
from dataset import get_class_names


class CIFAR100Inference:
    """CIFAR-100 inference class for HuggingFace Spaces"""
    
    def __init__(self, model_path="best_model.pth"):
        # OLD CODE: Basic inference without proper model loading
        # NEW CODE: Proper model loading with device detection
        self.device = self._get_device()
        self.model = self._load_model(model_path)
        self.class_names = get_class_names()
        self.transform = self._get_transform()
        
    def _get_device(self):
        """Get the best available device"""
        # OLD CODE: Only CUDA support
        # NEW CODE: Support for Apple GPU (MPS) and CUDA
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
            return torch.device('mps')  # Apple GPU support
        else:
            return torch.device('cpu')
    
    def _load_model(self, model_path):
        """Load the trained ResNet-34 model"""
        # OLD CODE: Load model without proper error handling
        # NEW CODE: Load model with proper error handling and device placement
        try:
            model = ResNet34(num_classes=100)
            
            # Try to load the model weights
            if torch.cuda.is_available():
                state_dict = torch.load(model_path, map_location='cuda')
            elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
                state_dict = torch.load(model_path, map_location='mps')
            else:
                state_dict = torch.load(model_path, map_location='cpu')
            
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()
            
            print(f"✅ Model loaded successfully on {self.device}")
            return model
            
        except FileNotFoundError:
            print(f"❌ Model file {model_path} not found. Using untrained model.")
            model = ResNet34(num_classes=100)
            model.to(self.device)
            model.eval()
            return model
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            model = ResNet34(num_classes=100)
            model.to(self.device)
            model.eval()
            return model
    
    def _get_transform(self):
        """Get image preprocessing transforms"""
        # OLD CODE: Basic transforms without proper normalization
        # NEW CODE: Proper CIFAR-100 normalization
        return transforms.Compose([
            transforms.Resize((32, 32)),  # Resize to CIFAR-100 size
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5071, 0.4867, 0.4408],  # CIFAR-100 mean
                std=[0.2675, 0.2565, 0.2761]   # CIFAR-100 std
            )
        ])
    
    def predict(self, image):
        """Make prediction on uploaded image"""
        # OLD CODE: Basic prediction without proper error handling
        # NEW CODE: Robust prediction with error handling
        try:
            # Convert PIL image to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Apply transforms
            input_tensor = self.transform(image).unsqueeze(0)
            input_tensor = input_tensor.to(self.device)
            
            # Make prediction
            with torch.no_grad():
                outputs = self.model(input_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                
                predicted_class = predicted.item()
                confidence_score = confidence.item()
                
                # Get top 5 predictions
                top5_prob, top5_indices = torch.topk(probabilities, 5)
                top5_prob = top5_prob.squeeze().cpu().numpy()
                top5_indices = top5_indices.squeeze().cpu().numpy()
                
                # Format results
                result = {
                    'predicted_class': self.class_names[predicted_class],
                    'confidence': f"{confidence_score:.2%}",
                    'top5_predictions': [
                        f"{self.class_names[idx]}: {prob:.2%}"
                        for idx, prob in zip(top5_indices, top5_prob)
                    ]
                }
                
                return result
                
        except Exception as e:
            return {
                'predicted_class': f"Error: {str(e)}",
                'confidence': "0%",
                'top5_predictions': []
            }


def create_gradio_interface():
    """Create Gradio interface for CIFAR-100 inference"""
    # OLD CODE: Basic Gradio interface without proper styling
    # NEW CODE: Enhanced Gradio interface with better styling and information
    
    # Initialize inference model
    inference_model = CIFAR100Inference()
    
    # Create Gradio interface
    with gr.Blocks(
        title="ResNet-34 CIFAR-100 Classifier",
        theme=gr.themes.Soft(),
        css="""
        .main-container { max-width: 800px; margin: 0 auto; }
        .header { text-align: center; margin-bottom: 2rem; }
        .info-box { background-color: #f0f0f0; padding: 1rem; border-radius: 8px; margin: 1rem 0; }
        """
    ) as interface:
        
        gr.HTML("""
        <div class="header">
            <h1>🖼️ ResNet-34 CIFAR-100 Classifier</h1>
            <p>Upload an image to classify it into one of 100 CIFAR-100 categories</p>
        </div>
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                # Input image
                input_image = gr.Image(
                    type="pil",
                    label="Upload Image",
                    height=300
                )
                
                # Predict button
                predict_btn = gr.Button(
                    "🔍 Classify Image",
                    variant="primary",
                    size="lg"
                )
                
                # Example images
                gr.Examples(
                    examples=[
                        ["https://upload.wikimedia.org/wikipedia/commons/thumb/5/50/Vd-Orig.png/256px-Vd-Orig.png"],
                        ["https://upload.wikimedia.org/wikipedia/commons/thumb/1/15/Cat_August_2010-4.jpg/256px-Cat_August_2010-4.jpg"],
                        ["https://upload.wikimedia.org/wikipedia/commons/thumb/9/9e/Automobile_racing_circuit.jpg/256px-Automobile_racing_circuit.jpg"]
                    ],
                    inputs=input_image,
                    label="Example Images"
                )
            
            with gr.Column(scale=1):
                # Output results
                predicted_class = gr.Textbox(
                    label="Predicted Class",
                    interactive=False
                )
                
                confidence = gr.Textbox(
                    label="Confidence",
                    interactive=False
                )
                
                top5_predictions = gr.Textbox(
                    label="Top 5 Predictions",
                    lines=5,
                    interactive=False
                )
        
        # Information section
        with gr.Row():
            gr.HTML("""
            <div class="info-box">
                <h3>📋 About CIFAR-100</h3>
                <p>CIFAR-100 is a dataset of 100 classes with 600 images each (500 training + 100 test). 
                Each image is 32x32 pixels in RGB format.</p>
                
                <h3>🏗️ Model Architecture</h3>
                <p>This app uses a ResNet-34 model trained from scratch on CIFAR-100 to achieve 73% accuracy.</p>
                
                <h3>💡 Tips</h3>
                <ul>
                    <li>Upload clear, well-lit images</li>
                    <li>Images will be resized to 32x32 pixels</li>
                    <li>Works best with objects similar to CIFAR-100 classes</li>
                </ul>
            </div>
            """)
        
        # Prediction function
        def predict_image(image):
            if image is None:
                return "Please upload an image", "0%", "No predictions available"
            
            result = inference_model.predict(image)
            
            top5_text = "\n".join(result['top5_predictions']) if result['top5_predictions'] else "No predictions available"
            
            return (
                result['predicted_class'],
                result['confidence'],
                top5_text
            )
        
        # Connect components
        predict_btn.click(
            fn=predict_image,
            inputs=input_image,
            outputs=[predicted_class, confidence, top5_predictions]
        )
        
        # Auto-predict on image upload
        input_image.change(
            fn=predict_image,
            inputs=input_image,
            outputs=[predicted_class, confidence, top5_predictions]
        )
    
    return interface


def main():
    """Main function to launch the Gradio app"""
    print("🚀 Starting ResNet-34 CIFAR-100 Gradio App...")
    print("=" * 50)
    
    # Create and launch interface
    interface = create_gradio_interface()
    
    # Launch with public sharing for HuggingFace Spaces
    interface.launch(
        server_name="0.0.0.0",  # Allow external access
        server_port=7860,       # Default Gradio port
        share=False,            # Set to True for public sharing
        debug=True              # Enable debug mode
    )


if __name__ == "__main__":
    main()

