"""Verified transport of public requirement fields across declared workflow edges."""

import json

from topoflow.experiments.collector import DurableRunner


class RelayProtocolError(ValueError):
    """A malformed or altered relay is a protocol failure, not a quality score."""


def parse_relay(text):
    value = text.strip()
    if value.startswith("```") and value.endswith("```"):
        value = "\n".join(value.splitlines()[1:-1])
    try:
        parsed = json.loads(value)
    except ValueError as exc:
        raise RelayProtocolError("Relay is not JSON") from exc
    if not isinstance(parsed, dict):
        raise RelayProtocolError("Relay must be an object")
    return parsed


class VerifiedRequirementRunner(DurableRunner):
    def run_full(self, graph):
        self.graph = graph
        self.delivered = {}
        return super().run_full(graph)

    def available(self, node_id):
        available = dict(self.graph.metadata["owned_payloads"].get(str(node_id), {}))
        if self.graph.metadata["topology_name"] == "broadcast_chain":
            available.update(self.graph.metadata["public_contract_payload"])
        for edge in self.graph.edges:
            if edge.dst == node_id:
                available.update(
                    {k: v for k, v in self.delivered.get(edge.src, {}).items() if v is not None}
                )
        return available

    def _build_prompt(self, node, task, upstream_outputs):
        available = self.available(node.node_id)
        role = ("behavior" if node.node_id == 0 else "contract") if node.node_id < 2 else None
        if role:
            authoritative = {role: available[role]}
        else:
            authoritative = {key: available.get(key) for key in ["behavior", "contract"]}
        return (
            f"Interface and role assignment: {task}\n"
            "AUTHORITATIVE REQUIREMENT PAYLOAD (the source text, not the interface line):\n"
            + json.dumps(authoritative, ensure_ascii=False)
            + (
                "\nCopy your assigned field exactly as JSON; do not write code."
                if node.node_id < 2
                else "\nMerge these fields exactly as JSON, preserving nulls; do not write code."
                if node.node_id == 2
                else "\nImplement the interface using the available requirements. "
                "Return one complete Python code block."
            )
        )

    def _call_llm(self, node, prompt):
        response = super()._call_llm(node, prompt)
        if node.node_id == 3:
            return response
        try:
            parsed = parse_relay(response.choices[0].message.content)
            available = self.available(node.node_id)
            if node.node_id < 2:
                field = "behavior" if node.node_id == 0 else "contract"
                expected = {field: available[field]}
            else:
                expected = {key: available.get(key) for key in ["behavior", "contract"]}
            if parsed != expected:
                raise RelayProtocolError(
                    "Relay changed or omitted authoritative requirement fields"
                )
            self.delivered[node.node_id] = parsed
        except RelayProtocolError:
            self.blocked = True
            raise
        return response
