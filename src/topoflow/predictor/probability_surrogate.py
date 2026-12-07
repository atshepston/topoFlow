"""Load frozen development probability ensembles for the existing search API."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

import numpy as np
import torch
from torch import nn

from topoflow.predictor.probabilistic import ProbabilityPredictor, probability_data


class ProbabilitySurrogate(nn.Module):
    """Average frozen probabilities; cache only public text embeddings in memory.

    The source-label ensemble is experimental. Loading it does not establish
    target-model calibration or an advantage for topology edits.
    """

    def __init__(self, models, vectors, embedder=None):
        super().__init__()
        if not models:
            raise ValueError("Need at least one fitted probability model")
        if any(not bool(model.fitted) for model in models):
            raise ValueError("All ensemble members must have fitted normalization")
        self.models = nn.ModuleList(models)
        self.vectors = dict(vectors)
        self.embedder = embedder
        self.eval()

    def prepare_graph(self, graph, embed_dim=64):
        # Legacy embed_dim is intentionally irrelevant: this model uses full vectors.
        needed = {graph.metadata["task"], *(n.content for n in graph.nodes)}
        for text in sorted(needed):
            if text in self.vectors:
                continue
            config = getattr(self.embedder, "config", None)
            if config is None or not config.strict or not config.api_base or config.dim != 1024:
                raise ValueError(
                    "Uncached text requires a strict full-dimensional semantic embedder"
                )
            vector = np.asarray(self.embedder.embed(text), dtype=np.float32)
            if vector.shape != (1024,) or not np.isfinite(vector).all():
                raise ValueError("Invalid semantic embedding")
            self.vectors[text] = vector.tolist()
        return probability_data(graph, self.vectors)

    def forward(self, data):
        probability = torch.stack([model(data)[0] for model in self.models]).mean(0)
        # Search consumes the first return value; log probabilities preserve the
        # same averaged distribution for classification consumers.
        p = probability.clamp(1e-7, 1 - 1e-7)
        return probability, torch.stack([torch.log1p(-p), torch.log(p)], dim=1)


def load_probability_surrogate(directory, policy="selected_gat", embedder=None):
    """Load three selected checkpoints, validating their evidence bindings."""

    def read(path):
        return json.loads(path.read_text())

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    protocol_path = directory / "protocol.json"
    protocol = read(protocol_path)
    if protocol["protocol"] != "full-source-probability-development-v1":
        raise ValueError("Unsupported probability study")
    cache_path = directory / "embeddings.json"
    manifest = read(directory / "embedding_manifest.json")
    if digest(cache_path) != manifest["sha256"]:
        raise ValueError("Frozen semantic cache changed")
    if embedder is not None:
        config = getattr(embedder, "config", None)
        if config is None or config.model != manifest["model"]:
            raise ValueError("Embedding model must match the frozen feature cache")
    models = []
    for fold in range(len(protocol["folds"])):
        selection = read(directory / f"fold{fold}/selection.json")[policy]
        checkpoint = (directory / selection["checkpoint"]).resolve()
        if not checkpoint.is_relative_to(directory.resolve()):
            raise ValueError("Checkpoint escapes study directory")
        if digest(checkpoint) != selection["sha256"]:
            raise ValueError("Selected checkpoint changed")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(saved, Mapping) or saved["protocol_sha256"] != digest(protocol_path):
            raise ValueError("Checkpoint protocol differs")
        if saved["embedding_sha256"] != manifest["sha256"]:
            raise ValueError("Checkpoint semantic features differ")
        model = ProbabilityPredictor(**saved["config"])
        model.load_state_dict(saved["state_dict"])
        models.append(model.eval())
    return ProbabilitySurrogate(models, read(cache_path), embedder)
