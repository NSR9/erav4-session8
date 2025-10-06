import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """Basic ResNet block for ResNet18/34"""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        # OLD CODE: Standard ResNet block without batch normalization
        # NEW CODE: ResNet block with batch normalization and proper structure
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        # OLD CODE: out = F.relu(self.conv1(x))
        # NEW CODE: Proper ResNet forward pass with batch normalization
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNetBase(nn.Module):
    """Base class for ResNet-18/34 variants on CIFAR-sized images"""

    def __init__(self, block_config, num_classes=100, dropout_rate=0.2):
        super().__init__()
        # OLD CODE: Specific to ResNet-34 only
        # NEW CODE: Generalize to support ResNet-18 and ResNet-34 via block_config

        self.in_planes = 64
        self.dropout_rate = dropout_rate

        # Initial convolution layer (3x3 for CIFAR, stride 1)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        # ResNet stages using provided block configuration
        self.layer1 = self._make_layer(BasicBlock, 64, block_config[0], stride=1)
        self.layer2 = self._make_layer(BasicBlock, 128, block_config[1], stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, block_config[2], stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, block_config[3], stride=2)

        # Head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(self.dropout_rate)
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

        self._initialize_weights()

    def _make_layer(self, block, planes, num_blocks, stride):
        """Create a layer with multiple blocks"""
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # OLD CODE: Only ResNet-34 forward
        # NEW CODE: Shared forward for both ResNet-18 and ResNet-34
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        # out = self.dropout(out)
        out = self.fc(out)
        return out


class ResNet18(ResNetBase):
    """ResNet-18 for CIFAR-100 (2,2,2,2 blocks)"""

    def __init__(self, num_classes=100, dropout_rate=0.2):
        # OLD CODE: Not available
        # NEW CODE: Provide ResNet-18 variant
        super().__init__(block_config=[2, 2, 2, 2], num_classes=num_classes, dropout_rate=dropout_rate)


class ResNet34(ResNetBase):
    """ResNet-34 for CIFAR-100 (3,4,6,3 blocks)"""

    def __init__(self, num_classes=100, dropout_rate=0.2):
        # OLD CODE: Dedicated implementation
        # NEW CODE: Use shared base with config for 34 layers
        super().__init__(block_config=[3, 4, 6, 3], num_classes=num_classes, dropout_rate=dropout_rate)

    def get_torch_summary(self):
        """Get model summary using torchsummary"""
        from torchsummary import summary
        # OLD CODE: use_cuda = torch.cuda.is_available()
        # OLD CODE: device = torch.device("cuda" if use_cuda else "cpu")
        # NEW CODE: Check for Apple MPS (Metal Performance Shaders) availability
        use_mps = torch.backends.mps.is_available() and torch.backends.mps.is_built()
        device = torch.device("mps" if use_mps else "cpu")
        model = ResNet34(num_classes=100).to(device)
        summary(model, input_size=(3, 32, 32))


def create_model(arch: str = "resnet34", num_classes: int = 100, dropout_rate: float = 0.2):
    """Factory to create ResNet-18 or ResNet-34.

    arch: one of {"resnet18", "resnet34"}
    """
    # OLD CODE: Only ResNet-34
    # NEW CODE: Allow selecting between ResNet-18 and ResNet-34
    arch = arch.lower()
    if arch == "resnet18":
        return ResNet18(num_classes=num_classes, dropout_rate=dropout_rate)
    if arch == "resnet34":
        return ResNet34(num_classes=num_classes, dropout_rate=dropout_rate)
    raise ValueError(f"Unsupported architecture: {arch}")


if __name__ == "__main__":
    # Test the model
    print("Testing ResNet-34 model for CIFAR-100...")
    
    # Create model
    model = create_model(num_classes=100)
    
    # Print model structure
    print(f"Model created: {model.__class__.__name__}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    x = torch.randn(1, 3, 32, 32)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: (1, 100)")
    
    # Try to get model summary
    try:
        model.get_torch_summary()
    except Exception as e:
        print(f"Could not generate model summary: {e}")
    
    print("Model test completed successfully!")
