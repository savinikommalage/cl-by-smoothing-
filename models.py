import torch.nn as nn
import torchvision.models as models


def create_resnet18(num_classes: int = 10) -> nn.Module:
    """
    ResNet18 adapted for CIFAR-10:
    - 3x3 conv, stride=1, padding=1
    - remove maxpool
    - final fc for num_classes
    """
    model = models.resnet18(weights=None)  # torchvision >= 0.13
    model.conv1 = nn.Conv2d(
        3, 64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False
    )
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
