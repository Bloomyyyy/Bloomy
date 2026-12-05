"""Архітектури та спільна підготовка зображень."""
import torch
from torch import nn
from torchvision import models, transforms

ARCHS = ["simple_cnn", "resnet50", "mobilenet_v3_large", "efficientnet_b0", "convnext_tiny"]
NUM_CLASSES = 102
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

eval_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

strong_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.3, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.TrivialAugmentWide(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
    transforms.RandomErasing(p=0.25),
])

# --aug у train.py: без аугментації, базова (як у перших запусках), посилена
TRAIN_TFS = {"none": eval_tf, "basic": train_tf, "strong": strong_tf}


def simple_cnn():
    layers, in_ch = [], 3
    for out_ch in (32, 64, 128, 256):
        layers += [nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch),
                   nn.ReLU(), nn.MaxPool2d(2)]
        in_ch = out_ch
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Dropout(0.3), nn.Linear(256, NUM_CLASSES))


def build(arch, pretrained=True):
    """Повертає (модель, її класифікаційний шар)."""
    if arch == "simple_cnn":
        net = simple_cnn()
        return net, net[-1]
    net = getattr(models, arch)(weights="DEFAULT" if pretrained else None)
    if arch == "resnet50":
        net.fc = nn.Linear(net.fc.in_features, NUM_CLASSES)
        return net, net.fc
    head = nn.Linear(net.classifier[-1].in_features, NUM_CLASSES)
    net.classifier[-1] = head
    return net, head


def load_checkpoint(path):
    """Повертає (модель у режимі eval на CPU, словник чекпойнта)."""
    ckpt = torch.load(path, map_location="cpu")
    net, _ = build(ckpt["arch"], pretrained=False)
    net.load_state_dict(ckpt["state"])
    return net.eval(), ckpt


def cam_layer(net, arch):
    """Останній згортковий блок, з якого Grad-CAM бере карти ознак."""
    if arch == "simple_cnn":
        return net[15]  # MaxPool останнього блоку (перед AdaptiveAvgPool)
    if arch == "resnet50":
        return net.layer4
    return net.features[-1]
