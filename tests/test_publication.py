"""Publication checks must catch private files without revealing their values."""

from scripts.check_publication import content_problem, path_problem, private_values


def test_local_configuration_values_and_hostnames_are_checked(tmp_path, monkeypatch):
    for name in ["TOPOFLOW_LLM_API_BASE", "TOPOFLOW_LLM_API_KEY", "TOPOFLOW_EMBEDDING_API_BASE"]:
        monkeypatch.delenv(name, raising=False)
    config = tmp_path / "config"
    config.mkdir()
    (config / "test.local.yaml").write_text(
        "llm:\n  api_base: https://private-example.invalid/v1\n  api_key: secret-example-value\n"
    )
    secrets = private_values(tmp_path)
    assert content_problem(b"private-example.invalid", secrets) == "known private connection value"
    assert content_problem(b"secret-example-value", secrets) == "known private connection value"
    assert content_problem(b"public text", secrets) is None


def test_public_documentation_results_are_allowed_but_raw_outputs_are_not():
    from pathlib import Path

    assert path_problem(Path("docs/results/confirmation.csv")) is None
    assert path_problem(Path("config/example.yaml")) is None
    assert path_problem(Path("results/run/attempt.json"))
    assert path_problem(Path("config/default.yaml"))
    assert path_problem(Path("config/qwen.local.yaml"))
    assert path_problem(Path(".env"))


def test_credential_detection_returns_a_reason_without_the_token():
    token = b"ghp_" + b"x" * 36
    reason = content_problem(token, set())
    assert reason == "possible credential token"
    assert token.decode() not in reason
    assert content_problem(b"task-conditioned-gnn-development-v1", set()) is None
