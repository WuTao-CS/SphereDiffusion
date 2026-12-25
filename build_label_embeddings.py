"""Rebuild the DRSE table from an explicit class order and CLIP text tower."""
import argparse
from pathlib import Path
import numpy as np
import torch
from transformers import CLIPTextModel, CLIPTokenizer


LABELS = (
    "background", "wall", "floor", "cabinet", "bed", "chair", "sofa", "table",
    "door", "window", "bookshelf", "picture", "counter", "blinds", "desk",
    "shelves", "curtain", "dresser", "pillow", "mirror", "floor mat", "clothes",
    "ceiling", "books", "refrigerator", "television", "paper", "towel",
    "shower curtain", "box", "whiteboard", "person", "night stand", "toilet",
    "sink", "lamp", "bathtub", "bag", "other structure", "other furniture",
    "other prop", "Unknown",
)


@torch.no_grad()
def encode_labels(tokenizer, encoder, labels=LABELS):
    if len(labels) != 42 or labels[-1].lower() != "unknown" or not all(labels):
        raise ValueError("Provide labels for IDs 0..40 followed by Unknown")
    prompts = [f"a photo of a {label}" for label in labels]
    tokens = tokenizer(prompts, padding=True, return_tensors="pt")
    result = encoder(**tokens.to(encoder.device)).pooler_output.float()
    if result.shape != (42, 768):
        raise ValueError("Expected a 768-dimensional CLIP text encoder")
    return result


def build(labels, model_id):
    tokenizer = CLIPTokenizer.from_pretrained(model_id)
    encoder = CLIPTextModel.from_pretrained(model_id).eval()
    return encode_labels(tokenizer, encoder, labels).cpu().numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("labels", type=Path)
    parser.add_argument("--model", default="openai/clip-vit-large-patch14")
    parser.add_argument("--output", type=Path, default=Path("class_emb_rebuilt.npy"))
    args = parser.parse_args()
    labels = [v.strip() for v in args.labels.read_text(encoding="utf-8").splitlines()]
    np.save(args.output, build(labels, args.model))
