"""Offline regression checks. The fake generator never calls a model."""
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluation import eval_humaneval as he, eval_mbpp as mb
from evaluation import humaneval_postprocess as hp

PROMPT = "def twice(x):\n    '''Double a number.'''\n"
TEST = "def check(candidate):\n    assert candidate(100791) == 201582\n"


@pytest.mark.parametrize("suffix", ["", "check(twice)\n",
    "def test_check():\n    check(twice)\ntest_check()\n"])
def test_checks_run_exactly_once(suffix):
    test = TEST + suffix
    def score(body):
        return hp._evaluate_with_postprocess_check(PROMPT, body, test, "twice", 5)[0]
    assert not score("    raise AssertionError('negative control')\n")
    assert score("    if hasattr(twice, 'ran'):\n        raise ValueError\n    twice.ran = True\n    return x*2\n")
    assert not score("")


def test_zero_exit_before_assertions_finish_fails():
    ok, error, _ = hp._evaluate_with_postprocess_check(
        PROMPT, "    raise SystemExit(0)", TEST, "twice", 5
    )
    assert not ok
    assert "before finishing" in error


def test_missing_or_vacuous_tests_fail():
    for test in ("", "def check(candidate):\n    pass\n", "def check("):
        assert not hp._evaluate_with_postprocess_check(PROMPT, "    return 1", test, "twice", 5)[0]


def test_no_reindent_after_loop():
    body = "    n = 0\n    for i in range(2):\n        n += x\n    return n\n"
    assert hp._normalize_completion(body, "twice") == body.rstrip()
    assert hp._evaluate_with_postprocess_check(PROMPT, body, TEST, "twice", 5)[0]


@pytest.mark.parametrize("dataset", ["mbpp", "humaneval"])
@pytest.mark.parametrize("mode", ["--use_orchestrator", "--local_model_dir"])
def test_generation_boundary(monkeypatch, tmp_path, dataset, mode):
    path = tmp_path / "tasks.jsonl"
    out = tmp_path / "clean.json"
    row = dict(task_id=1, prompt=PROMPT, entry_point="twice", test=TEST,
               code="def twice(x): return x*2 # SECRET", canonical_solution="SECRET",
               completion="    return x*2", test_list=["assert twice(100791) == 201582"])
    if dataset == "mbpp":
        row["prompt"] = "Double a number.\n\ndef twice(x):"
    path.write_text(json.dumps(row) + "\n", encoding="utf8")
    calls = []
    def fake_generator(**kw):
        task, = kw["tasks"]
        assert set(task) <= {"task_id", "name", "entry_point", "source", "dataset", "prompt", "stop_tokens"}
        assert "Double a number" in task["prompt"]
        assert not any(k in str(task) for k in ("100791", "201582", "SECRET", "Output constraints"))
        if mode == "--use_orchestrator":
            assert kw["inference_visibility"] == "public_only" and not kw["enable_postprocess_repair"]
        calls.append(task)
        answers = {he._task_name(task): "    raise AssertionError('negative control')"}
        return (answers, {}) if mode == "--use_orchestrator" else answers
    monkeypatch.setattr(he, "_auto_generate_solutions_orchestrator", fake_generator)
    monkeypatch.setattr(he, "_auto_generate_solutions", fake_generator)
    module, flag = (mb, "--mbpp_tasks") if dataset == "mbpp" else (he, "--tasks")
    argv = ["test", flag, str(path), "--out", str(out), mode]
    if mode == "--local_model_dir":
        argv.append("fake")
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    report = json.loads(out.read_text(encoding="utf8"))
    assert report["total"] == 1 and report["passed"] == 0
    assert "negative control" in report["results"][0]["error"]
    with pytest.raises(SystemExit, match="fresh output path"):
        module.main()
    assert len(calls) == 1
