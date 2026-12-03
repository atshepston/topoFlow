"""TopoFlow: GNN predictors as surrogates for agentic workflow topology search.

Lightweight graph learning for agentic workflows. Given execution graphs of
LLM multi-agent workflows (nodes = agent-turns, edges = messages/dependencies),
we (1) train a GNN to predict workflow performance, and (2) use it as a cheap
surrogate to search over communication topologies.
"""

__version__ = "0.1.0"
