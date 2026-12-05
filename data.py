"""Розбиття даних.

official -- офіційне розбиття Oxford 102 (train і val по 10 фото на вид, test 6149).
resplit  -- усі 8189 фото разом, по кожному виду 70% train, 10% val, 20% test (seed 42).
            Train утричі більший, але test інший, тож метрики не порівнюються з official.
"""
import random
from collections import defaultdict

from torch.utils.data import ConcatDataset, Subset
from torchvision.datasets import Flowers102

SPLITS = ("train", "val", "test")
FRACTIONS = {"train": 0.7, "val": 0.1}  # решта -- test


def _flowers(split, tf):
    return Flowers102("data", split=split, transform=tf, download=True)


def _resplit_indices(labels, seed=42):
    by_class = defaultdict(list)
    for i, y in enumerate(labels):
        by_class[y].append(i)
    rng = random.Random(seed)
    out = {s: [] for s in SPLITS}
    for idx in by_class.values():
        rng.shuffle(idx)
        n_train = round(len(idx) * FRACTIONS["train"])
        n_val = round(len(idx) * FRACTIONS["val"])
        out["train"] += idx[:n_train]
        out["val"] += idx[n_train:n_train + n_val]
        out["test"] += idx[n_train + n_val:]
    return out


def dataset(split, tf, mode="official"):
    """Частина split ('train', 'val', 'test') у режимі mode ('official' або 'resplit')."""
    if mode == "official":
        return _flowers(split, tf)
    parts = [_flowers(s, tf) for s in SPLITS]
    labels = [y for p in parts for y in p._labels]
    return Subset(ConcatDataset(parts), _resplit_indices(labels)[split])


def class_names():
    ds = _flowers("train", None)
    return getattr(ds, "classes", None) or [f"class {i}" for i in range(102)]
