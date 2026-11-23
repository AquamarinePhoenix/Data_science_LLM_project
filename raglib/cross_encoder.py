"""Optional cross-encoder reranking for the strongest embedding candidates."""

from __future__ import annotations

import os

from raglib import config

_cross_encoder = None
_cross_encoder_tokenizer = None


def get_cross_encoder():
    global _cross_encoder, _cross_encoder_tokenizer
    if _cross_encoder is None:
        try:
            os.environ.setdefault("USE_TF", "0")
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "Cross-encoder reranking is enabled but the required "
                "Transformers/PyTorch packages are not installed. "
                "Run: pip install -r requirements.txt"
            ) from error
        _cross_encoder_tokenizer = AutoTokenizer.from_pretrained(
            config.CROSS_ENCODER_MODEL
        )
        _cross_encoder = AutoModelForSequenceClassification.from_pretrained(
            config.CROSS_ENCODER_MODEL
        )
        _cross_encoder.eval()
    return _cross_encoder


def rerank_results(question: str, candidates: list[dict]) -> list[dict]:
    """Rerank passages with a cross encoder and update ranks."""
    if not candidates:
        return []

    model = get_cross_encoder()
    tokenizer = _cross_encoder_tokenizer
    pairs = [
        [question, item["text"]]
        for item in candidates
    ]
    try:
        import torch
        encoded = tokenizer(
            [pair[0] for pair in pairs],
            [pair[1] for pair in pairs],
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(**encoded).logits
        if logits.shape[-1] == 1:
            scores = torch.sigmoid(logits[:, 0]).cpu().tolist()
        else:
            scores = torch.softmax(logits, dim=-1)[:, -1].cpu().tolist()
    except Exception as error:
        raise RuntimeError(
            f"Could not run cross-encoder model '{config.CROSS_ENCODER_MODEL}'. "
            "Check that it is available locally or can be downloaded."
        ) from error

    reranked = list(candidates)
    for item, score in zip(reranked, scores):
        item["cross_encoder_score"] = float(score)
    reranked.sort(
        key=lambda item: item["cross_encoder_score"],
        reverse=True,
    )
    for rank, item in enumerate(reranked, start=1):
        item["rank"] = rank
        item["score"] = item["cross_encoder_score"]
    return reranked
