"""Оцінювання збережених моделей.

    python evaluate.py checkpoints/efficientnet_b0.pt                 # test
    python evaluate.py checkpoints/*.pt --split val                   # порівняння за валідацією

Для кожної моделі: top-1/top-5/macro F1, точність по видах (окремо --cls, типово rose),
найчастіші плутанини та матриця плутанини. Файли -- у reports/.
Розбиття (official чи resplit) береться з чекпойнта.
"""
import argparse
import csv
import os

import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader

from data import dataset
from model import eval_tf, load_checkpoint
from names_uk import label


def predict(net, ds, batch=64):
    """Ймовірності (N, 102) і правильні мітки (N,) для всього набору."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net.to(device)
    probs, targets = [], []
    with torch.no_grad():
        for x, y in DataLoader(ds, batch, num_workers=2):
            probs.append(net(x.to(device)).softmax(1).cpu())
            targets.append(y)
    net.cpu()
    return torch.cat(probs), torch.cat(targets)


def plot_confusion(cm, classes, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(22, 22))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ticks = range(len(classes))
    ax.set_xticks(ticks, classes, rotation=90, fontsize=6)
    ax.set_yticks(ticks, classes, fontsize=6)
    ax.set_xlabel("передбачено")
    ax.set_ylabel("правильний вид")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def report(path, split, cls, out):
    net, ckpt = load_checkpoint(path)
    classes = ckpt["classes"]
    mode = ckpt.get("split", "official")
    probs, y = predict(net, dataset(split, eval_tf, mode))
    pred = probs.argmax(1)
    top1 = (pred == y).float().mean().item()
    top5 = (probs.topk(5).indices == y[:, None]).any(1).float().mean().item()
    f1 = f1_score(y, pred, average="macro", zero_division=0)

    name = os.path.splitext(os.path.basename(path))[0]
    stem = os.path.join(out, f"{name}_{split}")
    cm = confusion_matrix(y, pred, labels=range(len(classes)))
    per_class = cm.diagonal() / cm.sum(1).clip(min=1)

    print(f"\n== {name} ({mode}, {split}, {len(y)} фото) ==")
    print(f"top1 {top1:.3f}, top5 {top5:.3f}, macro F1 {f1:.3f}")

    with open(f"{stem}_per_class.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["class", "uk", "n", "accuracy", "most_confused_with", "times"])
        for i in per_class.argsort():
            row = cm[i].copy()
            row[i] = 0
            j = row.argmax()
            w.writerow([classes[i], label(classes[i]), cm[i].sum(), f"{per_class[i]:.3f}",
                        classes[j] if row[j] else "", row[j]])

    print("найгірші види:")
    for i in per_class.argsort()[:5]:
        print(f"  {per_class[i]:.3f}  {label(classes[i])} (n={cm[i].sum()})")

    if cls in classes:
        i = classes.index(cls)
        row = cm[i].copy()
        row[i] = 0
        wrong = ", ".join(f"{classes[j]} {row[j]}" for j in row.argsort()[::-1][:3] if row[j])
        print(f"{label(cls)}: точність {per_class[i]:.3f} ({cm[i, i]} з {cm[i].sum()}); "
              f"помилки: {wrong or 'немає'}")
        print(f"  місце за точністю: {int((per_class < per_class[i]).sum()) + 1} з {len(classes)}")

    off = cm.copy()
    off[range(len(classes)), range(len(classes))] = 0
    print("найчастіші плутанини (правильний -> передбачено):")
    for k in off.ravel().argsort()[::-1][:5]:
        i, j = divmod(int(k), len(classes))
        print(f"  {off[i, j]:3d}  {classes[i]} -> {classes[j]}")

    plot_confusion(cm, classes, f"{stem}_confusion.png", f"{name}, {split}: top-1 {top1:.3f}")
    print(f"файли: {stem}_per_class.csv, {stem}_confusion.png")
    return {"model": name, "split": mode, "top1": top1, "top5": top5, "macro_f1": f1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--cls", default="rose", help="вид, точність якого вивести окремо")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = [report(p, args.split, args.cls, args.out) for p in args.checkpoints]
    if len(rows) > 1:
        rows.sort(key=lambda r: -r["top1"])
        path = os.path.join(args.out, f"compare_{args.split}.csv")
        with open(path, "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)
        print(f"\nпорівняння ({args.split}), найкраща зверху -> {path}")
        for r in rows:
            print(f"  {r['top1']:.3f}  {r['model']} ({r['split']})")
        if len({r["split"] for r in rows}) > 1:
            print("  увага: моделі з різних розбиттів оцінено на різних фото")


if __name__ == "__main__":
    main()
