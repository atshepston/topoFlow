"""Configuration management for TopoFlow.

All hyperparameters, paths, and model choices are centralized in a
pydantic config so experiments are reproducible and swappable.
"""

from __future__ import annotations

from pydantic import BaseModel


class ModelConfig(BaseModel):
    """GNN model configuration."""

    model_type: str = "gcn"  # "gcn" or "gat"
    hidden_dim: int = 64
    num_layers: int = 2
    heads: int = 4  # for GAT
    dropout: float = 0.1
    embed_dim: int = 64


class TrainingConfig(BaseModel):
    """Training configuration."""

    epochs: int = 50
    lr: float = 1e-3
    batch_size: int = 16
    weight_decay: float = 1e-4


class SearchConfig(BaseModel):
    """Topology search configuration."""

    k: int = 5  # number of top candidates to validate
    allow_add: bool = True
    allow_remove: bool = True


class LLMConfig(BaseModel):
    """LLM backend configuration (litellm, swappable).

    Set model, endpoint, and credentials in the ignored local configuration
    or through TOPOFLOW_LLM_* environment variables.
    """

    model: str = "openai/your-model"
    api_base: str = ""
    api_key: str = ""
    temperature: float = 0.0
    max_tokens: int = 2000
    reasoning_effort: str = "low"
    total_budget: int = 250_000
    max_context_per_agent: int = 10_000


class EmbeddingConfig(BaseModel):
    """Semantic embedding endpoint (llama.cpp, OpenAI-compatible /v1/embeddings).

    When api_base is empty, features fall back to the hash embedding.
    """

    api_base: str = ""
    model: str = "Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0"
    dim: int = 64
    timeout: float = 10.0


class Config(BaseModel):
    """Top-level configuration."""

    model: ModelConfig = ModelConfig()
    training: TrainingConfig = TrainingConfig()
    search: SearchConfig = SearchConfig()
    llm: LLMConfig = LLMConfig()
    embeddings: EmbeddingConfig = EmbeddingConfig()
    data_dir: str = "data/raw"
    seed: int = 42


def default_config() -> Config:
    """Return the default configuration."""
    return Config()


def load_config(path: str | None = None) -> Config:
    """Load a config from a YAML file, or return defaults if no path.

    Args:
        path: Path to a YAML config file. If None, returns defaults.

    Returns:
        A Config instance.
    """
    import os

    import yaml  # type: ignore

    data = {}
    if path is not None:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
    cfg = Config(**data)
    for env, obj, field in [
        ("TOPOFLOW_LLM_API_BASE", cfg.llm, "api_base"),
        ("TOPOFLOW_LLM_API_KEY", cfg.llm, "api_key"),
        ("TOPOFLOW_LLM_MODEL", cfg.llm, "model"),
        ("TOPOFLOW_EMBEDDING_API_BASE", cfg.embeddings, "api_base"),
    ]:
        if env in os.environ:
            setattr(obj, field, os.environ[env])
    return cfg
