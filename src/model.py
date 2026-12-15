import torch
from torch import nn
from torchvision.models import resnet18


class Encoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.net = resnet18(weights="DEFAULT" if pretrained else None)

    def forward(self, x):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        out = []
        for layer in (n.layer1, n.layer2, n.layer3, n.layer4):
            x = layer(x)
            out.extend([x.mean((2, 3)), x.flatten(2).std(2)])
        return torch.cat(out, 1)


def head():
    return nn.Sequential(
        nn.BatchNorm1d(1920),
        nn.Dropout(0.3),
        nn.Linear(1920, 256),
        nn.BatchNorm1d(256),
        nn.GELU(),
        nn.Dropout(0.35),
        nn.Linear(256, 10),
    )


class Classifier(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.encoder = Encoder(False)
        self.heads = nn.ModuleList(head() for _ in range(n))

    def forward(self, x):
        z = self.encoder(x)
        return torch.stack([h(z) for h in self.heads]).mean(0)
