"""Model definitions for CIFAR-10 training.

MLP is a faithful replica of the Unity network (3072 -> 256 -> 10, ReLU),
so results can be compared directly. CNN is the "next step" that actually
exploits the GPU and reaches much higher accuracy.
"""
import torch.nn as nn


class MLP(nn.Module):
    """Matches the Unity fully-connected network.

    Unity uses Softmax + CrossEntropy on the output. In PyTorch we leave the
    final layer as raw logits and use nn.CrossEntropyLoss (which applies
    log-softmax internally) - mathematically the same training signal.
    """

    def __init__(self, layer_sizes=(3072, 256, 10)):
        super().__init__()
        layers = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            # ReLU on every layer except the output (output stays as logits)
            if i < len(layer_sizes) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = x.flatten(1)
        return self.net(x)


class CNN(nn.Module):
    """Small VGG-style ConvNet for CIFAR-10. ~80-85% test accuracy."""

    def __init__(self, num_classes=10):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(3, 32), block(32, 32), nn.MaxPool2d(2),     # 32x32 -> 16x16
            block(32, 64), block(64, 64), nn.MaxPool2d(2),    # 16x16 -> 8x8
            block(64, 128), nn.MaxPool2d(2),                  # 8x8 -> 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name):
    if name == "mlp":
        return MLP()
    if name == "cnn":
        return CNN()
    raise ValueError(f"Unknown model '{name}' (use 'mlp' or 'cnn')")
