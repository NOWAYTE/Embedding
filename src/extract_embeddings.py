import os
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    # last_hidden_state: [B, T, H]
    # attention_mask: [B, T]
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)  # [B,T,1]
    summed = (last_hidden_state * mask).sum(dim=1)  # [B,H]
    counts = mask.sum(dim=1).clamp(min=1e-9)        # [B,1]
    return summed / counts


@torch.no_grad()
def main():
    os.makedirs("artifacts", exist_ok=True)

    # Choose a small, stable model for tonight (fast). You can change later.
    model_name = "distilbert-base-uncased"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv("data/prompts.csv")
    prompts = df["prompt"].astype(str).tolist()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
    model.to(device)
    model.eval()

    # DistilBERT has 6 layers; hidden_states includes embeddings + layers (7 total)
    # We'll take layers: 0 (embeddings), mid, last
    # We'll compute CLS for each selected layer, plus mean pooling on last layer.
    batch_size = 16
    selected_layers = [0, 3, -1]  # adjust if you use a different model

    cls_by_layer = {str(l): [] for l in selected_layers}
    mean_last = []

    for i in tqdm(range(0, len(prompts), batch_size), desc="Embedding extraction"):
        batch = prompts[i:i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        out = model(**enc)
        hidden_states = out.hidden_states  # tuple(len = layers+1): each [B,T,H]

        for l in selected_layers:
            hs = hidden_states[l]  # [B,T,H]
            cls_vec = hs[:, 0, :]   # CLS token representation
            cls_by_layer[str(l)].append(cls_vec.detach().cpu().numpy())

        last = hidden_states[-1]
        pooled = mean_pool(last, enc["attention_mask"])
        mean_last.append(pooled.detach().cpu().numpy())

    # Stack and save
    saved = {}
    for l, chunks in cls_by_layer.items():
        saved[f"cls_layer_{l}"] = np.concatenate(chunks, axis=0)

    saved["mean_last"] = np.concatenate(mean_last, axis=0)

    np.savez("artifacts/embeddings.npz", **saved)
    df.to_csv("artifacts/metadata.csv", index=False)

    print("Done.")
    print("Model:", model_name)
    for k, v in saved.items():
        print(k, v.shape)
    print("Saved to artifacts/embeddings.npz and artifacts/metadata.csv")


if __name__ == "__main__":
    main()
