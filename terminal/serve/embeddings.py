"""serve/embeddings.py - POST /v1/embeddings in OpenAI's shape, from the loaded model.

Off unless the config has "embeddings_api": true AND the engine can embed.  NO ENGINE CAN YET: this is the server's
side only, so on a real server the route still answers 404.  What an engine has to offer:

    engine.embed(ids, cancel) -> list[float]    one vector for one input's token ids: the final-layer hidden states
                                                (after the output norm, before the output head), averaged over the
                                                tokens.  It must leave the conversation cache as it was.

The server normalises the vector (L2).  A chat model is not trained for similarity, so how well these vectors search
is not known and has to be measured.  Vectors belong to the loaded model: another model means embedding again.
"""
from __future__ import annotations

import base64
import math
import struct

MAX_INPUTS = 2048                      # OpenAI's limit on one request's array


def parse_request(req: dict) -> tuple[list[str], str]:
    """-> (the input strings, the encoding format).  ValueError (a 400) for anything else."""
    value = req.get("input")
    texts = [value] if isinstance(value, str) else value
    if isinstance(texts, list) and texts and all(isinstance(t, (int, list)) for t in texts):
        # OpenAI takes token ids, but a client's ids are another tokenizer's (LangChain sends OpenAI's by default):
        # read as this model's they would embed other text without any error
        raise ValueError("input as token ids is not supported; send text (LangChain: "
                         "check_embedding_ctx_length=False)")
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) and t for t in texts):
        raise ValueError("input must be a non-empty string or an array of non-empty strings")
    if len(texts) > MAX_INPUTS:
        raise ValueError(f"input holds {len(texts)} strings; at most {MAX_INPUTS}")
    encoding = req.get("encoding_format")
    encoding = "float" if encoding is None else encoding
    if encoding not in ("float", "base64"):
        raise ValueError('encoding_format must be "float" or "base64"')
    if req.get("dimensions") is not None:
        # shortening a vector is only meaningful for a model trained for it (Matryoshka)
        raise ValueError("dimensions is not supported: this model's vectors cannot be shortened")
    return texts, encoding


def normalise(vector) -> list[float]:
    norm = math.sqrt(math.fsum(v * v for v in vector))
    if not vector or not math.isfinite(norm) or norm == 0.0:
        raise RuntimeError("the engine returned an unusable embedding")
    return [v / norm for v in vector]


def encode(vector: list[float], encoding: str):
    """The vector as the reply carries it; base64 is little-endian float32, as OpenAI's."""
    if encoding == "base64":
        return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")
    return vector


def response(vectors: list, model: str, tokens: int, encoding: str) -> dict:
    return {"object": "list",
            "data": [{"object": "embedding", "index": i, "embedding": encode(v, encoding)}
                     for i, v in enumerate(vectors)],
            "model": model,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}
