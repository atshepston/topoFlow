"""Validate actual isolated execution, including failures and time limits."""

import shutil

import pytest

from scripts.isolated_eval import (
    EvaluationInfrastructureError,
    evaluate_code,
    extract_python,
    image_identity,
)


@pytest.fixture(scope="module")
def image():
    if not shutil.which("docker"):
        pytest.skip("Docker not installed")
    try:
        return image_identity()
    except EvaluationInfrastructureError:
        pytest.skip("Local evaluator image unavailable")


def test_artifact_extraction_does_not_use_tests_to_pick_a_block():
    text = "```python\ndef answer(): return 0\n```\n```python\ndef answer(): return 1\n```"
    assert extract_python(text) == "def answer(): return 0\n"
    assert extract_python("Here is some prose") is None


def test_correct_and_wrong_code_receive_objective_scores(image):
    tests = ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"]
    good = evaluate_code("def add(a,b): return a+b", tests, image=image)
    bad = evaluate_code("def add(a,b): return a-b", tests, image=image)
    assert good["score"] == 1
    assert bad["score"] == 0


def test_each_test_uses_a_fresh_namespace(image):
    result = evaluate_code(
        "counter=[]", ["counter.append(1); assert len(counter)==1"] * 2, image=image
    )
    assert result["score"] == 1


def test_prints_and_infinite_loops_do_not_break_the_harness(image):
    result = evaluate_code(
        "print('noise');\nwhile True: pass", ["assert True"], image=image, test_timeout=0.2
    )
    assert result["score"] == 0
    assert result["tests"][0]["error"].startswith("TimeoutError")


def test_evaluator_has_no_writable_project_or_root_filesystem(image):
    code = "open('/topoflow-probe', 'w').write('test')"
    result = evaluate_code(code, ["assert True"], image=image)
    assert result["score"] == 0
    assert "OSError" in result["tests"][0]["error"]


def test_published_task_prompts_exclude_reference_code_and_tests():
    import json

    from scripts.published_search import prepare_tasks
    from topoflow.graph.combined_dataset import _graph_to_dict

    row = {
        "source": "mbpp_aflow",
        "task_id": 74,
        "workflow_id": 1,
        "label": 1,
        "task": "public task",
        "nodes": {str(i): "Role {problem} {test_fail}" for i in range(4)},
        "edge_index": [[0, 1], [1, 2], [2, 3]],
        "model": "gpt-4o-mini",
    }
    fixture = {
        "task_id": 74,
        "prompt": "Implement a function.",
        "code": "def public_api(x): return 987654321",
        "test_list": ["assert public_api(0) == 987654321"],
    }
    task = prepare_tasks([row], [fixture], count=1)[0]
    visible = json.dumps(_graph_to_dict(task["graph"]))
    assert "987654321" not in visible
    assert "assert public_api" not in visible
    assert "public_api(x)" in visible
    assert task["graph"].performance == 0
    assert task["output_id"] == 3
