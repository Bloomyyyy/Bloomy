"""Навчання: python train.py --arch efficientnet_b0

Експерименти:
    --aug none|basic|strong   без аугментації / базова / посилена
    --freeze                  основа заморожена всі епохи (навчається лише голова)
    --split resplit           більше навчальних даних (див. data.py)
Чекпойнт: checkpoints/<arch>.pt для типових налаштувань, інакше checkpoints/<arch>-<опції>.pt.
"""
import argparse
import csv
import os
import time

import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from data import class_names, dataset
from model import ARCHS, TRAIN_TFS, build, eval_tf

FIELDS = ["arch", "aug", "backbone", "split", "val_top1",
          "top1", "top5", "macro_f1", "size_mb", "cpu_ms"]


def evaluate(net, loader, device):
    net.eval()
    preds, targets, top5 = [], [], 0
    with torch.no_grad():
        for x, y in loader:
            best = net(x.to(device)).topk(5).indices.cpu()
            preds += best[:, 0].tolist()
            targets += y.tolist()
            top5 += (best == y[:, None]).any(1).sum().item()
    n = len(targets)
    top1 = sum(p == t for p, t in zip(preds, targets)) / n
    return top1, top5 / n, f1_score(targets, preds, average="macro", zero_division=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=ARCHS, default="efficientnet_b0")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--head-epochs", type=int, default=5, help="епохи з замороженою основою")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--aug", choices=list(TRAIN_TFS), default="basic")
    ap.add_argument("--freeze", action="store_true", help="не розморожувати основу")
    ap.add_argument("--split", choices=["official", "resplit"], default="official")
    args = ap.parse_args()
    scratch = args.arch == "simple_cnn"
    if args.freeze and scratch:
        ap.error("--freeze не має сенсу для simple_cnn: її вчимо з нуля")

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def loader(split, tf, shuffle=False):
        ds = dataset(split, tf, args.split)
        return ds, DataLoader(ds, args.batch, shuffle=shuffle, num_workers=2)

    train_ds, train_dl = loader("train", TRAIN_TFS[args.aug], shuffle=True)
    _, val_dl = loader("val", eval_tf)
    _, test_dl = loader("test", eval_tf)
    classes = class_names()
    print(f"train {len(train_ds)}, val {len(val_dl.dataset)}, test {len(test_dl.dataset)}")

    net, head = build(args.arch)
    net.to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    warmup = 0 if scratch else args.epochs if args.freeze else args.head_epochs
    backbone = "scratch" if scratch else "frozen" if args.freeze else "finetune"
    options = [o for o, default in ((args.aug, "basic"), (backbone, "finetune"),
                                    (args.split, "official")) if o != default and o != "scratch"]
    os.makedirs("checkpoints", exist_ok=True)
    path = f"checkpoints/{'-'.join([args.arch] + options)}.pt"
    meta = {"arch": args.arch, "classes": classes, "aug": args.aug,
            "backbone": backbone, "split": args.split}
    best = -1.0

    for epoch in range(args.epochs):
        frozen = epoch < warmup
        if epoch == 0 or epoch == warmup:
            for p in net.parameters():
                p.requires_grad = not frozen
            for p in head.parameters():
                p.requires_grad = True
            lr = 1e-3 if frozen or scratch else 1e-4
            opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, warmup if frozen else args.epochs - warmup)

        # Поки основа заморожена, її BatchNorm теж не повинен оновлюватися
        net.train(not frozen)
        head.train()
        if frozen:
            for m in net.modules():
                if isinstance(m, nn.Dropout):
                    m.train()

        total = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(net(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        sched.step()

        val_acc = evaluate(net, val_dl, device)[0]
        print(f"епоха {epoch + 1}: loss {total / len(train_ds):.3f}, val {val_acc:.3f}")
        if val_acc > best:
            best = val_acc
            torch.save({**meta, "val_top1": val_acc, "state": net.state_dict()}, path)

    # Тест рахуємо один раз, на найкращій за валідацією моделі
    net.load_state_dict(torch.load(path, map_location=device)["state"])
    top1, top5, f1 = evaluate(net, test_dl, device)

    net.cpu().eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        net(x)
        start = time.perf_counter()
        for _ in range(20):
            net(x)
    ms = (time.perf_counter() - start) / 20 * 1000
    size = os.path.getsize(path) / 1e6

    new = not os.path.exists("results.csv")
    with open("results.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(FIELDS)
        w.writerow([args.arch, args.aug, backbone, args.split, f"{best:.4f}", f"{top1:.4f}",
                    f"{top5:.4f}", f"{f1:.4f}", f"{size:.1f}", f"{ms:.1f}"])
    print(f"{path}: val top1 {best:.3f}; тест: top1 {top1:.3f}, top5 {top5:.3f}, F1 {f1:.3f}")


if __name__ == "__main__":
    main()