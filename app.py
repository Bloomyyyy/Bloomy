"""Вебзастосунок: python app.py [шлях до моделі] [--threshold 0.5]

Поріг «Не впевнений» підбирає threshold.py.
"""
import argparse

import gradio as gr
import torch

from model import eval_tf, load_checkpoint
from names_uk import label

ap = argparse.ArgumentParser()
ap.add_argument("checkpoint", nargs="?", default="checkpoints/efficientnet_b0.pt")
ap.add_argument("--threshold", type=float, default=0.5)
args = ap.parse_args()

net, ckpt = load_checkpoint(args.checkpoint)
names = [label(c) for c in ckpt["classes"]]


def predict(image):
    if image is None:
        return {}, "Завантажте фото."
    with torch.no_grad():
        probs = net(eval_tf(image.convert("RGB"))[None]).softmax(1)[0]
    top = probs.topk(3)
    result = {names[i]: float(p) for p, i in zip(top.values, top.indices.tolist())}
    note = ("" if top.values[0] >= args.threshold
            else "Не впевнений. Спробуйте чіткіше фото квітки зблизька.")
    return result, note


gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Фото квітки"),
    outputs=[gr.Label(label="Топ-3 види"), gr.Textbox(label="Примітка")],
    title="Розпізнавання квітів",
).launch()
