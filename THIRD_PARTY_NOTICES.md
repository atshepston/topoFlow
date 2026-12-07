# Third-party software and resources

TopoFlow's original code is currently unlicensed. The following dependencies
and resources remain subject to their own licenses. This document records
principal licenses and provenance, rather than replacing upstream license texts
or auditing every component bundled in dependency wheels.

## Software

| Component | Use | Principal license/source |
| --- | --- | --- |
| PyTorch | Neural training and tensor operations | [BSD-style core license](https://github.com/pytorch/pytorch/blob/main/LICENSE); bundled components have additional licenses |
| PyTorch Geometric | GCN/GAT layers, pooling, graph batches | [MIT](https://github.com/pyg-team/pytorch_geometric/blob/master/LICENSE) |
| NetworkX | Graph processing | BSD-3-Clause |
| NumPy, SciPy, pandas, scikit-learn, threadpoolctl | Numerical processing and baseline models | BSD-3-Clause |
| Hugging Face Datasets and Hub, Requests | Data/model access and HTTP requests | Apache-2.0 |
| LiteLLM core, Pydantic, Typer, PyYAML | Model requests, configuration, CLI | MIT; LiteLLM enterprise material has separate terms |
| Matplotlib | Figures | [PSF-based project license](https://matplotlib.org/stable/project/license.html), with bundled notices |
| pytest, Ruff | Testing and linting | MIT |
| llama.cpp | External model serving | [MIT](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) |
| PyMuPDF | Optional PDF inspection | [AGPL-3.0 or commercial](https://pymupdf.readthedocs.io/en/latest/about.html) |

Dependency versions are recorded in `requirements-lock.txt`. The optional
analysis dependencies are separate from the predictor's runtime requirements.
No third-party model weights are included in the repository.

## Datasets and workflow prompts

- **FLORA-Bench / Coding-AF:** the [dataset card](https://huggingface.co/datasets/YuanshuoZhang/FLORA-Bench)
  declares Apache-2.0. See Zhang et al., *GNNs as Predictors of Agentic Workflow
  Performances*, [arXiv:2503.11301](https://arxiv.org/abs/2503.11301).
  Coding-AF includes MBPP/HumanEval tasks and AFlow-derived operator prompts.
  These are benchmark inputs; TopoFlow does not import the AFlow execution engine.
- **MBPP:** downloaded from Google Research at revision
  `f82046ba5aabbbb427dbfd38a254d26bff08b533`, whose repository
  [license](https://github.com/google-research/google-research/blob/f82046ba5aabbbb427dbfd38a254d26bff08b533/LICENSE)
  is Apache-2.0. Cite Austin et al., *Program Synthesis with Large Language
  Models*, [arXiv:2108.07732](https://arxiv.org/abs/2108.07732).
- **HumanEval:** upstream coding-task provenance within Coding-AF;
  [MIT](https://github.com/openai/human-eval/blob/master/LICENSE).
- **AFlow/MetaGPT:** upstream operator-prompt provenance;
  [MetaGPT's current license is MIT](https://github.com/FoundationAgents/MetaGPT/blob/main/LICENSE).
  Exact historical prompt-specific provenance has not been independently traced.

The downloader pins file revisions and SHA-256 checksums in
`scripts/download_benchmarks.py`. Dataset-card declarations do not supersede
the licenses of incorporated upstream material. Raw benchmark data is excluded
from Git.

## Models

- [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/LICENSE):
  Apache-2.0 base-model license; used externally in Q8_0 GGUF format.
- [Qwen3-Embedding-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF):
  Apache-2.0, externally served Q8_0 release, 1,024-dimensional frozen features.

The exact conversion repository/revision of the externally served 4B GGUF is
not established by the dependency inventory. This repository does not distribute
those weights or claim a complete conversion-provenance audit. Historical runs
using other models are described separately in `EXPERIMENTS.md`.

## Public result files

The CSVs and figures under `docs/` are selected project outputs. Their local
source artifacts and checksums are recorded in `docs/results/manifest.json`.
They do not include raw third-party datasets, credentials, or model weights.
