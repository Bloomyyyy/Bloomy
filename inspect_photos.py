"""Перевірка власних фото: топ-3 і Grad-CAM (куди дивиться модель).

    python inspect_photos.py checkpoints/efficientnet_b0.pt photos/closeup photos/other

Для кожного фото друкує топ-3 і зберігає reports/gradcam/<папка>_<фото>.png
(оригінал і теплова карта для першого варіанта).
"""
import argparse
import os

import torch
from PIL import Image

from model import cam_layer, eval_tf, load_checkpoint
from names_uk import label

EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def image_paths(items):
    paths = []
    for item in items:
        if os.path.isdir(item):
            paths += sorted(os.path.join(item, f) for f in os.listdir(item)
                            if f.lower().endswith(EXTS))
        else:
            paths.append(item)
    return paths


def load_image(path):
    return Image.open(path).convert("RGB")


def gradcam(net, layer, x, cls=None):
    """Повертає (ймовірності, карта 224x224 у [0, 1]) для класу cls (типово -- найімовірнішого)."""
    store = {}

    def hook(_, __, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = layer.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            logits = net(x)
            cls = logits.argmax(1).item() if cls is None else cls
            net.zero_grad()
            logits[0, cls].backward()
    finally:
        handle.remove()
    weights = store["grad"].mean((2, 3), keepdim=True)
    cam = (weights * store["act"]).sum(1, keepdim=True).relu()
    cam = torch.nn.functional.interpolate(cam, x.shape[-2:], mode="bilinear")[0, 0].detach()
    cam = cam / cam.max().clamp(min=1e-8)
    return logits.softmax(1)[0].detach(), cam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("photos", nargs="+", help="фото або папки з фото")
    ap.add_argument("--out", default="reports/gradcam")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    net, ckpt = load_checkpoint(args.checkpoint)
    layer = cam_layer(net, ckpt["arch"])
    classes = ckpt["classes"]
    os.makedirs(args.out, exist_ok=True)

    for path in image_paths(args.photos):
        img = load_image(path)
        x = eval_tf(img)[None]
        probs, cam = gradcam(net, layer, x)
        top = probs.topk(3)
        lines = [f"{p:.0%} {label(classes[i])}" for p, i in zip(top.values, top.indices.tolist())]
        print(f"{path}: " + "; ".join(lines))

        shown = (x[0].permute(1, 2, 0) * torch.tensor([0.229, 0.224, 0.225])
                 + torch.tensor([0.485, 0.456, 0.406])).clamp(0, 1).numpy()
        fig, axes = plt.subplots(1, 2, figsize=(8, 4.4))
        axes[0].imshow(shown)
        axes[1].imshow(shown)
        axes[1].imshow(cam.numpy(), cmap="jet", alpha=0.45)
        for ax in axes:
            ax.axis("off")
        fig.suptitle("\n".join(lines), fontsize=9)
        fig.tight_layout()
        folder = os.path.basename(os.path.dirname(os.path.abspath(path)))
        name = os.path.splitext(os.path.basename(path))[0]
        fig.savefig(os.path.join(args.out, f"{folder}_{name}.png"), dpi=100)
        plt.close(fig)
    print(f"Grad-CAM: {args.out}/")


if __name__ == "__main__":
    main()
