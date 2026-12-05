"""Вебзастосунок: python app.py [шлях до моделі]"""
import sys

import gradio as gr
import torch

from model import build, eval_tf

THRESHOLD = 0.5  # підберіть на валідаційних і сторонніх фото

path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/efficientnet_b0.pt"
ckpt = torch.load(path, map_location="cpu")
net, _ = build(ckpt["arch"], pretrained=False)
net.load_state_dict(ckpt["state"])
net.eval()


def predict(image):
    if image is None:
        return {}, "Завантажте фото."
    with torch.no_grad():
        probs = net(eval_tf(image.convert("RGB"))[None]).softmax(1)[0]
    top = probs.topk(3)
    result = {ckpt["classes"][i]: float(p) for p, i in zip(top.values, top.indices.tolist())}
    note = "" if top.values[0] >= THRESHOLD else "Не впевнений. Спробуйте чіткіше фото квітки зблизька."
    return result, note


gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Фото квітки"),
    outputs=[gr.Label(label="Топ-3 види"), gr.Textbox(label="Примітка")],
    title="Розпізнавання квітів",
).launch()