"""Explicit Python delivery protocol, separate from historical reflection prompts."""

import ast
import copy
import re

CONTRACT = "python-source-only-v1"
SYSTEM = (
    "You are the final implementation agent. Implement the required public Python interface. "
    "Return only complete, executable Python source code, including necessary imports. "
    "Do not include Markdown fences, analysis, explanations, examples, or test code. "
    "Use upstream work as suggestions; the public task and its stated boundary rules "
    "are authoritative. Produce the implementation immediately."
)
BLOCK_CONTRACT = "single-python-block-v2"
BLOCK_SYSTEM = (
    "You are the final implementation agent. Implement the required public Python interface. "
    "Return exactly one Markdown code block marked python, containing complete executable "
    "Python source code and necessary imports. Put no text before or after that block. "
    "Do not include analysis, explanations, examples, or test code. Use upstream work as "
    "suggestions; the public task and its stated boundary rules are authoritative. "
    "Produce the implementation immediately."
)


def apply_contract(graph, output_node_id, contract=CONTRACT):
    """Return the actual new pre-execution graph without changing historical inputs."""
    result = copy.deepcopy(graph)
    node = result.node_by_id(output_node_id)
    if contract not in {CONTRACT, BLOCK_CONTRACT}:
        raise ValueError("Unknown delivery contract")
    system = SYSTEM if contract == CONTRACT else BLOCK_SYSTEM
    node.content, node.token_cost = system, len(system) / 4
    result.metadata["delivery_contract"] = contract
    return result


def python_source(text):
    """Accept raw parseable source only. No fence stripping, repair, or test-based selection."""
    if not isinstance(text, str) or not text.strip():
        return None
    code = text.strip()
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    return code if tree.body else None


def python_block_source(text):
    """Accept one complete Python fence and no outside material, then parse its body."""
    if not isinstance(text, str):
        return None
    match = re.fullmatch(r"\s*```(?:python|py)[ \t]*\n(.*?)\n```\s*", text, re.I | re.S)
    return python_source(match.group(1)) if match else None
