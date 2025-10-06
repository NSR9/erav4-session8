#!/usr/bin/env python3
"""
Main entry point for ResNet-34 CIFAR-100 training
Following session7 structure with Apple GPU support
"""

import torch
import os
import sys
from datetime import datetime


def main():
    """Main function - entry point for training"""
    print("=" * 60)
    print("ResNet-34 CIFAR-100 Training")
    print("=" * 60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Check device availability
    print("🔍 Checking device availability...")
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device('mps')
        print("✅ Apple GPU (MPS) available")
    else:
        device = torch.device('cpu')
        print("⚠️  Using CPU (training will be slower)")
    print(f"Using device: {device}")
    print()
    
    # Check if required files exist
    required_files = ['model.py', 'dataset.py', 'training.py']
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        print(f"❌ Missing required files: {missing_files}")
        print("Please ensure all required files are present.")
        return False
    
    # Create data directory
    os.makedirs('data', exist_ok=True)
    
    try:
        # Import and run training
        print("🚀 Starting ResNet-34 training on CIFAR-100...")
        print("Target: 73% accuracy on CIFAR-100")
        print("Model: ResNet-34 (trained from scratch)")
        print("-" * 60)
        
        # Import training module
        from training import main as training_main
        
        # Run training
        best_accuracy = training_main()
        
        print("\n" + "=" * 60)
        print("TRAINING COMPLETED!")
        print("=" * 60)
        print(f"Best accuracy: {best_accuracy:.2f}%")
        print(f"Target accuracy: 73.00%")
        print(f"Target achieved: {'✅ YES' if best_accuracy >= 73.0 else '❌ NO'}")
        print()
        print("Files generated:")
        print("- training_curves.png (training plots)")
        print("- best_model.pth (best model weights)")
        print("- final_model.pth (final model weights)")
        
        return True
        
    except Exception as e:
        print(f"❌ Training failed with error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def check_requirements():
    """Check if required packages are installed"""
    print("📦 Checking requirements...")
    
    required_packages = [
        'torch',
        'torchvision', 
        'albumentations',
        'matplotlib',
        'tqdm',
        'numpy'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package}")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {missing_packages}")
        print("Please install missing packages:")
        print(f"pip install {' '.join(missing_packages)}")
        return False
    
    print("✅ All required packages are installed")
    return True


if __name__ == "__main__":
    print("ResNet-34 CIFAR-100 Training Pipeline")
    print("=" * 40)
    
    # Check if we're in the right directory
    if not os.path.exists('model.py'):
        print("❌ Please run this script from the session8 directory")
        sys.exit(1)
    
    # Check requirements
    if not check_requirements():
        print("\n❌ Requirements check failed. Please install missing packages.")
        sys.exit(1)
    
    # Run training
    success = main()
    
    if success:
        print("\n🎉 Training pipeline completed successfully!")
        print("\nNext steps:")
        print("1. Check training_curves.png for training visualization")
        print("2. Use best_model.pth for inference")
        print("3. Analyze results and experiment with hyperparameters")
    else:
        print("\n❌ Training pipeline failed. Check the error messages above.")
        sys.exit(1)
