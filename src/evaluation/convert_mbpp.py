from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


STOP_TOKENS = ["\ndef", "\n#", "\nif", "\nclass"]


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _extract_first_function_from_code(code: str) -> Optional[ast.FunctionDef]:
    if not code:
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            return node
    return None


def _extract_function_from_code_by_name(code: str, name: str) -> Optional[ast.FunctionDef]:
    if not code or not name:
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _extract_entry_point(row: Dict[str, Any]) -> Optional[str]:
    explicit = str(row.get("entry_point") or "").strip()
    if explicit:
        return explicit

    code = str(row.get("code") or "")
    fn = _extract_first_function_from_code(code)
    if fn is not None:
        return fn.name

    m = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", code)
    if m:
        return m.group(1)
    return None


def _build_signature(entry_point: str, code: str) -> str:
    fn = _extract_function_from_code_by_name(code, entry_point) or _extract_first_function_from_code(code)
    if fn is None:
        return f"def {entry_point}(*args, **kwargs):"

    args_src = ast.unparse(fn.args) if hasattr(ast, "unparse") else "*args, **kwargs"
    ret_src = ""
    if fn.returns is not None and hasattr(ast, "unparse"):
        ret_src = f" -> {ast.unparse(fn.returns)}"
    return f"def {entry_point}({args_src}){ret_src}:"


def _build_prompt(signature: str, text: str) -> str:
    doc = (text or "Implement the function according to the problem statement.").strip()
    doc = doc.replace('"""', '\\"\\"\\"')
    lines = doc.splitlines() if doc else []
    body = "\n".join(f"    {line}" for line in lines) if lines else "    "
    return f"{signature}\n    \"\"\"\n{body}\n    \"\"\"\n"


def _to_candidate_assert(assert_line: str, entry_point: str) -> str:
    line = str(assert_line).strip()
    if not line.startswith("assert "):
        raise ValueError("Expected an MBPP assertion")
    # Prefer replacing the declared entry point call.
    pattern = rf"\b{re.escape(entry_point)}\s*\("
    replaced = re.sub(pattern, "candidate(", line, count=1)
    if replaced != line:
        return replaced

    raise ValueError(f"Assertion does not call {entry_point}")


def _build_test_code(row: Dict[str, Any], entry_point: str, include_challenge: bool) -> str:
    setup = str(row.get("test_setup_code") or "").strip()
    imports = row.get("test_imports") or []
    if imports:
        setup = "\n".join([*imports, setup]).strip()
    tests: List[str] = list(row.get("test_list") or [])
    if include_challenge:
        tests.extend(list(row.get("challenge_test_list") or []))
    candidate_asserts = [_to_candidate_assert(x, entry_point) for x in tests]
    check_lines = ["def check(candidate):"]
    if candidate_asserts:
        check_lines.extend([f"    {line}" for line in candidate_asserts])
    else:
        raise ValueError(f"Missing MBPP tests for {entry_point}")
    check_block = "\n".join(check_lines)
    parts = []
    if setup:
        parts.append(setup)
    parts.append(check_block)
    parts.append("def test_check():")
    parts.append(f"    check({entry_point})")
    parts.append("")
    parts.append("test_check()")
    return "\n".join(parts) + "\n"


def convert_mbpp_rows(
    rows: List[Dict[str, Any]],
    *,
    include_challenge_tests: bool = False,
    name_prefix: str = "MBPP",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    converted: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    for row in rows:
        task_id = row.get("task_id")
        text = str(row.get("text") or row.get("prompt") or "").strip()
        if not text:
            raise ValueError(f"Missing MBPP statement for {task_id}")
        code = str(row.get("code") or "")
        entry_point = _extract_entry_point(row)
        if not entry_point:
            skipped.append({"task_id": task_id, "reason": "missing_entry_point"})
            continue

        match = re.search(rf"(?m)^def\s+{re.escape(entry_point)}\s*\(.*\)\s*(?:->.*?)?:?\s*\Z", text)
        if match:
            signature = match.group().strip().rstrip(":") + ":"
            text = text[:match.start()].strip()
        else:
            signature = _build_signature(entry_point, code)
        prompt = _build_prompt(signature, text)
        test_code = _build_test_code(row, entry_point, include_challenge_tests)

        mbpp_id = f"{name_prefix}_{task_id}"
        name = f"{mbpp_id}_{entry_point}"
        converted.append(
            {
                "name": name,
                "task_id": mbpp_id,
                "language": "py",
                "prompt": prompt,
                "entry_point": entry_point,
                "stop_tokens": STOP_TOKENS,
                "test": test_code,
                "original_task_id": task_id,
                "source": "mbpp",
            }
        )
    return converted, skipped


def convert_mbpp_file(
    input_path: str,
    output_path: str,
    *,
    include_challenge_tests: bool = False,
    max_samples: int = 0,
) -> Dict[str, Any]:
    rows = _load_jsonl(input_path)
    if max_samples and max_samples > 0:
        rows = rows[:max_samples]
    converted, skipped = convert_mbpp_rows(
        rows,
        include_challenge_tests=include_challenge_tests,
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for row in converted:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    return {
        "input_total": len(rows),
        "converted_total": len(converted),
        "skipped_total": len(skipped),
        "skipped": skipped,
        "output": str(out),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert MBPP jsonl to HumanEval-style tasks jsonl")
    parser.add_argument("--input", required=True, type=str, help="path to MBPP jsonl")
    parser.add_argument("--output", required=True, type=str, help="output jsonl path")
    parser.add_argument("--include_challenge_tests", action="store_true")
    parser.add_argument("--max_samples", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = convert_mbpp_file(
        input_path=args.input,
        output_path=args.output,
        include_challenge_tests=args.include_challenge_tests,
        max_samples=args.max_samples,
    )
    print(json.dumps(summary, ensure_ascii=True))


if __name__ == "__main__":
    main()
