from functools import lru_cache
from pathlib import Path

MODELS = {
    "dense": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    ),
    "rerank": (
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    ),
}


def download():
    from huggingface_hub import snapshot_download

    for repo, rev in MODELS.values():
        snapshot_download(
            repo,
            revision=rev,
            allow_patterns=[
                "*.json",
                "vocab.txt",
                "model.safetensors",
                "1_Pooling/config.json",
            ],
            ignore_patterns=["onnx/*", "openvino/*"],
        )


@lru_cache
def model(kind):
    from huggingface_hub import snapshot_download
    from sentence_transformers import CrossEncoder, SentenceTransformer
    import torch

    torch.set_num_threads(2)
    repo, rev = MODELS[kind]
    local = Path(".models") / rev
    path = (
        str(local)
        if local.is_dir()
        else snapshot_download(repo, revision=rev, local_files_only=True)
    )
    cls = SentenceTransformer if kind == "dense" else CrossEncoder
    return cls(path, device="cpu", local_files_only=True)


def embed(texts):
    return model("dense").encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    )


if __name__ == "__main__":
    download()
