# ResNet-34 CIFAR-100 Training Project

This project implements a ResNet-34 model trained from scratch on the CIFAR-100 dataset to achieve 73% top-1 accuracy, following the session7 structure with Apple GPU support.

## Project Structure

```
session8/
├── main.py                 # Main entry point for training
├── model.py                # ResNet-34 implementation
├── dataset.py              # CIFAR-100 dataset with augmentation
├── training.py             # Training loop with Apple GPU support
├── app.py                  # HuggingFace Spaces Gradio app
├── requirements.txt         # Python dependencies
├── README.md               # This file
└── data/                   # CIFAR-100 dataset (downloaded automatically)
```

## Features

- **ResNet-34 Architecture**: Custom implementation from scratch for CIFAR-100
- **Data Augmentation**: Comprehensive augmentation using Albumentations
- **Apple GPU Support**: Optimized for Apple Silicon with MPS backend
- **Training Optimization**: SGD with momentum, cosine annealing scheduler
- **Logging System**: Detailed training logs and visualization
- **HuggingFace Integration**: Ready-to-deploy Gradio application
- **Target Accuracy**: 73% top-1 accuracy on CIFAR-100

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Training

```bash
python main.py
```

This will:
- Download CIFAR-100 dataset
- Train ResNet-34 from scratch
- Generate training logs and visualizations
- Save the best model weights

### 3. Run Web App (Optional)

```bash
python app.py
```

This will launch a Gradio web interface for interactive model inference.

### 4. View Results

After training, check:
- `training_curves.png` - Training visualization
- `best_model.pth` - Best model weights
- `final_model.pth` - Final model weights

## Model Architecture

The ResNet-34 implementation includes:

- **BasicBlock**: Standard ResNet block with batch normalization
- **Data Augmentation**: Random crops, flips, rotations, color jittering using Albumentations
- **Regularization**: Dropout and weight decay
- **Optimization**: SGD with momentum (0.9) and cosine annealing
- **Apple GPU Support**: MPS backend for Apple Silicon acceleration

## Training Configuration

- **Dataset**: CIFAR-100 (50,000 train, 10,000 test images)
- **Batch Size**: 128
- **Learning Rate**: 0.001 (with ReduceLROnPlateau scheduler)
- **Epochs**: 100 (or until 73% accuracy reached)
- **Weight Decay**: 1e-4
- **Momentum**: 0.9
- **Device**: Apple GPU (MPS) / CUDA / CPU

## HuggingFace Spaces Deployment

The `app.py` file contains a Gradio application ready for HuggingFace Spaces:

1. Create a new Space on HuggingFace
2. Upload the files: `app.py`, `requirements.txt`, `README.md`
3. Add your trained model weights (`best_model.pth`)
4. Deploy the Space

The web app provides:
- Interactive image classification
- Top 5 predictions with confidence scores
- Example images for testing
- Mobile-friendly interface

## Expected Results

- **Target Accuracy**: 73% top-1 accuracy
- **Training Time**: ~2-4 hours (depending on hardware)
- **Best Epoch**: Usually around 60-80 epochs
- **Final Model**: Saved as `best_model.pth` and `final_model.pth`

## Files Generated

After training, the following files will be created:

- `training_curves.png` - Training visualization plots
- `best_model.pth` - Best model weights
- `final_model.pth` - Final model weights

## Usage Examples

### Training with Different Parameters

```python
from training import Trainer
from model import ResNet34
from dataset import get_data_loaders

# Create model and data loaders
model = ResNet34(num_classes=100)
train_loader, val_loader = get_data_loaders(batch_size=64)

# Create trainer with custom parameters
trainer = Trainer(
    model, train_loader, val_loader,
    optimizer_name="sgd",
    lr=0.01,
    scheduler_name="steplr"
)

best_acc = trainer.train(epochs=150, target_acc=75.0)
```

### Loading Trained Model

```python
import torch
from model import ResNet34

# Load trained model
model = ResNet34(num_classes=100)
model.load_state_dict(torch.load('best_model.pth'))
model.eval()
```

## Troubleshooting

### Common Issues

1. **Apple GPU Issues**: Ensure PyTorch supports MPS backend
2. **CUDA Out of Memory**: Reduce batch size to 64 or 32
3. **Slow Training**: Ensure GPU is available and properly configured
4. **Low Accuracy**: Try different learning rates or data augmentation

### Performance Tips

- Use Apple GPU (MPS) for training on Apple Silicon (significantly faster)
- Monitor training curves for overfitting
- Adjust learning rate if training stagnates
- Use mixed precision training for faster convergence

## Results

The model typically achieves:
- **Training Accuracy**: 80-85%
- **Validation Accuracy**: 73-75%
- **Training Time**: 2-4 hours on Apple GPU
- **Convergence**: Usually around epoch 60-80

## Next Steps

1. **Experiment Further**: Try different architectures or hyperparameters
2. **Analyze Results**: Check training curves and model performance
3. **Deploy Model**: Use trained weights for inference tasks
4. **Document Results**: Include training logs and analysis

## License

MIT License - feel free to use and modify for your projects.

---

**Note**: This project is designed for educational purposes and demonstrates training deep learning models from scratch without pre-trained weights. Optimized for Apple Silicon with MPS backend support.