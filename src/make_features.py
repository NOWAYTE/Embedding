import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def rowwise_cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # cosine per row
    num = (a * b).sum(axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    den = np.clip(den, 1e-9, None)
    return num / den


def main():
    emb = np.load("artifacts/embeddings.npz")
    meta = pd.read_csv("artifacts/metadata.csv")

    # Use two CLS layers for drift
    cls0 = emb["cls_layer_0"]
    clslast = emb["cls_layer_-1"]

    feat = pd.DataFrame({
        "id": meta["id"],
        "label": meta["label"],
        "attack_type": meta["attack_type"],
        "norm_cls0": np.linalg.norm(cls0, axis=1),
        "norm_clslast": np.linalg.norm(clslast, axis=1),
        "cos_cls0_last": rowwise_cos(cls0, clslast),
    })

    feat.to_csv("artifacts/features.csv", index=False)
    print("Wrote artifacts/features.csv")
    print(feat.groupby("label")[["norm_cls0", "norm_clslast", "cos_cls0_last"]].mean())


if __name__ == "__main__":
    main()
