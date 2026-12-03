"""Evaluate a single code artifact in a resource-limited, networkless container."""

import ast
import json
import re
import subprocess
import uuid


class EvaluationInfrastructureError(RuntimeError):
    """An evaluator failure must not become a zero-quality training label."""


def extract_python(text):
    """Use the first Python block, independent of any test outcomes."""
    blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = blocks[0] if blocks else text.strip()
    try:
        ast.parse(code)
    except SyntaxError:
        return None
    return code


HARNESS = r"""
import contextlib, io, json, signal, sys
request = json.load(sys.stdin)
class Sink:
    def write(self, text): return len(text)
    def flush(self): pass
def timeout(*args): raise TimeoutError("test exceeded CPU/wall allowance")
signal.signal(signal.SIGALRM, timeout)
results = []
for test in request["tests"]:
    namespace = {}
    try:
        signal.setitimer(signal.ITIMER_REAL, request["test_timeout"])
        with contextlib.redirect_stdout(Sink()), contextlib.redirect_stderr(Sink()):
            exec("\n".join(request["imports"]), namespace)
            exec(request["code"], namespace)
            exec(test, namespace)
        results.append({"passed": True, "error": None})
    except BaseException as exc:
        results.append({"passed": False, "error": type(exc).__name__ + ": " + str(exc)[:300]})
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
print("TOPOFLOW_RESULT=" + json.dumps(results))
"""


def image_identity(image="topoflow-evaluator:py311"):
    result = subprocess.run(
        ["docker", "image", "inspect", image, "--format", "{{.Id}}"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if result.returncode:
        raise EvaluationInfrastructureError(result.stderr.strip())
    return result.stdout.strip()


def evaluate_code(code, tests, imports=(), image="topoflow-evaluator:py311", test_timeout=10):
    if not tests:
        raise ValueError("Objective evaluation requires nonempty tests")
    if code is None:
        return {
            "score": 0.0,
            "passed": 0,
            "total": len(tests),
            "status": "invalid_artifact",
            "tests": [],
        }
    name = "topoflow-eval-" + uuid.uuid4().hex
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--memory",
        "256m",
        "--cpus",
        "1",
        "--pids-limit",
        "64",
        "--user",
        "65534:65534",
        "--workdir",
        "/tmp",
        "--tmpfs",
        "/tmp:rw,nosuid,noexec,size=16m",
        "--entrypoint",
        "python3",
        "-i",
        image,
        "-I",
        "-B",
        "-c",
        HARNESS,
    ]
    payload = json.dumps(
        {"code": code, "tests": list(tests), "imports": list(imports), "test_timeout": test_timeout}
    )
    try:
        completed = subprocess.run(
            command,
            input=payload,
            capture_output=True,
            text=True,
            timeout=max(15, len(tests) * test_timeout + 8),
        )
    except subprocess.TimeoutExpired:
        cleanup = subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=15)
        if cleanup.returncode:
            raise EvaluationInfrastructureError(
                "Timed-out evaluator could not be stopped"
            ) from None
        return {
            "score": 0.0,
            "passed": 0,
            "total": len(tests),
            "status": "runtime_timeout",
            "tests": [],
        }
    if completed.returncode in (125, 126, 127):
        raise EvaluationInfrastructureError(completed.stderr[-1000:])
    lines = [line for line in completed.stdout.splitlines() if line.startswith("TOPOFLOW_RESULT=")]
    if not lines:
        # A healthy daemon plus a terminated container indicates candidate code
        # failed at runtime, rather than a disconnected evaluation service.
        image_identity(image)
        return {
            "score": 0.0,
            "passed": 0,
            "total": len(tests),
            "status": "runtime_error",
            "tests": [],
            "exit_code": completed.returncode,
        }
    results = json.loads(lines[-1].removeprefix("TOPOFLOW_RESULT="))
    if len(results) != len(tests):
        raise EvaluationInfrastructureError("Evaluator returned the wrong number of tests")
    passed = sum(r["passed"] for r in results)
    return {
        "score": passed / len(tests),
        "passed": passed,
        "total": len(tests),
        "status": "evaluated",
        "tests": results,
    }
