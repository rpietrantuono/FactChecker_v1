"""Runs a module with stand-in embeddings, so the Hybrid runner can be tested
without downloading an embedding model:

    python tests/run_with_fake_embeddings.py Evaluation.Runners.Controlled.run_baseline_hybrid

The stand-in maps a text to a normalised bag-of-words vector (hashed tokens).
It is deterministic and has no relation to the quality of a real model.
"""

import hashlib
import math
import re
import runpy
import sys
import types

from langchain_core.embeddings import Embeddings

DIM = 256


def _vector(text):
    v = [0.0] * DIM
    for token in re.findall(r"\w+", text.lower()):
        v[int(hashlib.md5(token.encode()).hexdigest(), 16) % DIM] += 1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


class HuggingFaceEmbeddings(Embeddings):
    def __init__(self, model_name="", **kwargs):
        self.model_name = model_name

    def embed_documents(self, texts):
        return [_vector(t) for t in texts]

    def embed_query(self, text):
        return _vector(text)


fake = types.ModuleType("langchain_huggingface")
fake.HuggingFaceEmbeddings = HuggingFaceEmbeddings
sys.modules["langchain_huggingface"] = fake

if __name__ == "__main__":
    runpy.run_module(sys.argv[1], run_name="__main__")
