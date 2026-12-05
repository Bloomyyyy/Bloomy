"""Підбір порогу «Не впевнений».

    python threshold.py checkpoints/efficientnet_b0.pt --ood photos/other

Відповідь приймаємо, якщо найбільша ймовірність >= порогу. Хороший поріг пропускає
правильні відповіді на валідації і відкидає помилкові та сторонні фото (--ood: папка
з фото без квітів або з видами поза набором). Пропонується поріг, за якого середнє
цих двох частот найбільше. Гістограма -- у reports/.
"""
import argparse
import os

import torch

from data import dataset
from evaluate import predict
from inspect_photos import image_paths, load_image
from model import eval_tf, load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--ood", nargs="*", default=[], help="сторонні фото або папки з ними")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    net, ckpt = load_checkpoint(args.checkpoint)
    probs, y = predict(net, dataset("val", eval_tf, ckpt.get("split", "official")))
    conf, pred = probs.max(1)
    correct = pred == y
    good, bad = conf[correct], conf[~correct]

    ood = torch.tensor([])
    paths = image_paths(args.ood)
    if paths:
        with torch.no_grad():
            ood = torch.cat([net(eval_tf(load_image(p))[None]).softmax(1).max(1).values
                             for p in paths])
    reject = torch.cat([bad, ood])

    print(f"валідація: {len(y)} фото, правильних {len(good)}, помилкових {len(bad)}; "
          f"сторонніх {len(ood)}")
    print("поріг | правильні прийнято | помилкові відкинуто | сторонні відкинуто | бал")
    best_t, best_score = None, -1.0
    for t in [i / 20 for i in range(1, 20)]:
        kept = (good >= t).float().mean().item()
        rej_bad = (bad < t).float().mean().item() if len(bad) else float("nan")
        rej_ood = (ood < t).float().mean().item() if len(ood) else float("nan")
        score = (kept + (reject < t).float().mean().item()) / 2
        if score > best_score:
            best_t, best_score = t, score
        print(f" {t:.2f} | {kept:18.1%} | {rej_bad:19.1%} | {rej_ood:18.1%} | {score:.3f}")
    print(f"запропонований поріг: {best_t:.2f}  ->  python app.py {args.checkpoint} "
          f"--threshold {best_t:.2f}")
    if not len(ood):
        print("без --ood поріг підібрано лише за помилками на валідації; "
              "додайте сторонні фото, щоб він відкидав і їх")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.checkpoint))[0]
    path = os.path.join(args.out, f"{name}_threshold.png")
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = [i / 40 for i in range(41)]
    for values, text in ((good, "правильні"), (bad, "помилкові"), (ood, "сторонні")):
        if len(values):
            ax.hist(values.numpy(), bins, alpha=0.6, density=True, label=text)
    ax.axvline(best_t, color="black", linestyle="--", label=f"поріг {best_t:.2f}")
    ax.set_xlabel("найбільша ймовірність")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"гістограма: {path}")


if __name__ == "__main__":
    main()
