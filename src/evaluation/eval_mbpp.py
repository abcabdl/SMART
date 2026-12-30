from __future__ import annotations

import argparse
import ast
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional


SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluation.convert_mbpp import convert_mbpp_file
from evaluation import eval_humaneval
from evaluation import humaneval_postprocess


_MBPP_CONTROL_HEADER_RE = re.compile(
    r"^(?:if|elif|else|for|while|try|except|finally|with|match|case)\b.*:\s*$"
)


def _strip_tasks_arg(argv: List[str]) -> List[str]:
    cleaned: List[str] = []
    skip_next = False
    for i, token in enumerate(argv):
        if skip_next:
            skip_next = False
            continue
        if token == "--tasks":
            if i + 1 < len(argv):
                skip_next = True
            continue
        cleaned.append(token)
    return cleaned


def _ensure_include_tool_trace(argv: List[str]) -> List[str]:
    if "--include_tool_trace" not in argv:
        argv = list(argv) + ["--include_tool_trace"]
    return argv


def _ensure_postprocess_rounds(argv: List[str], rounds: int) -> List[str]:
    if "--postprocess_rounds" not in argv:
        argv = list(argv) + ["--postprocess_rounds", str(rounds)]
    return argv


def _prepare_mbpp_tasks_for_generation(tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return eval_humaneval._generation_tasks(tasks)


def _extract_completion_text(completion: str) -> str:
    return humaneval_postprocess._extract_code_block(str(completion or "")).strip("\n")


def _mbpp_is_full_def_completion(completion: str, entry_point: Optional[str]) -> bool:
    text = _extract_completion_text(completion)
    if not text.strip():
        return False
    if entry_point and re.match(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", text):
        return True
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if entry_point is None or node.name == entry_point:
                return True
    return False


def _mbpp_completion_shape(completion: str, entry_point: Optional[str]) -> str:
    text = _extract_completion_text(completion)
    if _mbpp_is_full_def_completion(text, entry_point):
        return "full_def"
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped and _MBPP_CONTROL_HEADER_RE.match(stripped):
            return "body_with_control"
    return "body_no_control"


def _mbpp_has_flattened_control_flow(completion: str, entry_point: Optional[str]) -> bool:
    text = _extract_completion_text(completion)
    if not text.strip():
        return False
    lines = text.splitlines()
    start_idx = 0
    if _mbpp_is_full_def_completion(text, entry_point):
        for idx, raw_line in enumerate(lines):
            if re.match(r"^\s*def\s+", raw_line):
                start_idx = idx + 1
                break
    for idx in range(start_idx, len(lines)):
        raw = lines[idx]
        stripped = raw.strip()
        if not stripped or not _MBPP_CONTROL_HEADER_RE.match(stripped):
            continue
        cur_indent = len(raw) - len(raw.lstrip())
        next_idx = idx + 1
        while next_idx < len(lines) and not lines[next_idx].strip():
            next_idx += 1
        if next_idx >= len(lines):
            continue
        next_indent = len(lines[next_idx]) - len(lines[next_idx].lstrip())
        if next_indent <= cur_indent:
            return True
    return False


def _completion_function_node(completion: str, entry_point: Optional[str]) -> Optional[ast.FunctionDef]:
    text = _extract_completion_text(completion)
    if not text.strip():
        return None
    if _mbpp_is_full_def_completion(text, entry_point):
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return None
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and (entry_point is None or node.name == entry_point):
                return node
        return None

    lines = text.splitlines()
    indented = "\n".join(("    " + line) if line.strip() and not line.startswith("    ") else line for line in lines)
    wrapped = f"def __mbpp_candidate__():\n{indented or '    pass'}\n"
    try:
        tree = ast.parse(wrapped)
    except SyntaxError:
        fixed = humaneval_postprocess._fix_missing_indents(text, entry_point)
        fixed_lines = fixed.splitlines()
        fixed_indented = "\n".join(
            ("    " + line) if line.strip() and not line.startswith("    ") else line
            for line in fixed_lines
        )
        try:
            tree = ast.parse(f"def __mbpp_candidate__():\n{fixed_indented or '    pass'}\n")
        except SyntaxError:
            return None
    node = tree.body[0] if tree.body else None
    return node if isinstance(node, ast.FunctionDef) else None


def _mbpp_return_risk(completion: str, entry_point: Optional[str]) -> Dict[str, Any]:
    fn = _completion_function_node(completion, entry_point)
    if fn is None:
        return {"return_in_loop": False, "return_in_conditional": False, "return_lines": []}

    return_lines: List[int] = []
    conditional_return_lines: List[int] = []

    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.loop_depth = 0
            self.conditional_depth = 0

        def visit_For(self, node: ast.For) -> None:
            self.loop_depth += 1
            self.generic_visit(node)
            self.loop_depth -= 1

        def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
            self.loop_depth += 1
            self.generic_visit(node)
            self.loop_depth -= 1

        def visit_While(self, node: ast.While) -> None:
            self.loop_depth += 1
            self.generic_visit(node)
            self.loop_depth -= 1

        def visit_If(self, node: ast.If) -> None:
            self.conditional_depth += 1
            self.generic_visit(node)
            self.conditional_depth -= 1

        def visit_Return(self, node: ast.Return) -> None:
            lineno = int(getattr(node, "lineno", 0) or 0)
            if self.loop_depth:
                return_lines.append(lineno)
            if self.conditional_depth:
                conditional_return_lines.append(lineno)

    Visitor().visit(fn)
    return {
        "return_in_loop": bool(return_lines),
        "return_in_conditional": bool(conditional_return_lines),
        "return_lines": return_lines[:8],
        "conditional_return_lines": conditional_return_lines[:8],
    }


def _mbpp_hard_gate_mode(completion: str, entry_point: Optional[str]) -> str:
    return "raw_full_def" if _mbpp_is_full_def_completion(completion, entry_point) else "wrapped_body"


def _syntax_precheck(
    prompt: str,
    completion: str,
    entry_point: Optional[str],
) -> Optional[str]:
    if not completion or not completion.strip():
        return None
    program = eval_humaneval._build_program(prompt, completion, "", entry_point)
    try:
        compile(program, "<mbpp_precheck>", "exec")
    except SyntaxError as exc:
        lineno = f" line {exc.lineno}" if exc.lineno else ""
        return f"{type(exc).__name__}: {exc.msg}{lineno}"
    return None


def _repair_hard_gate_error(
    prompt: str,
    completion: str,
    entry_point: Optional[str],
) -> Optional[str]:
    code = str(completion or "")
    if not code.strip():
        return "empty_after_normalize"
    syntax_error = _syntax_precheck(prompt, code, entry_point)
    if syntax_error:
        return str(syntax_error)
    gate_mode = _mbpp_hard_gate_mode(code, entry_point)
    if gate_mode == "raw_full_def" and entry_point:
        expected_params = humaneval_postprocess._extract_param_names_from_prompt(prompt, entry_point)
        if expected_params:
            try:
                tree = ast.parse(code)
            except SyntaxError as exc:
                lineno = f" line {exc.lineno}" if exc.lineno else ""
                return f"{type(exc).__name__}: {exc.msg}{lineno}"
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name == entry_point:
                    got_params = [arg.arg for arg in node.args.args]
                    if got_params and got_params != expected_params:
                        return (
                            "entry_point_signature_mismatch: "
                            f"expected ({', '.join(expected_params)}) got ({', '.join(got_params)})"
                        )
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate MBPP by converting it to HumanEval-style tasks and reusing eval_humaneval"
    )
    parser.add_argument("--mbpp_tasks", required=True, type=str, help="MBPP jsonl path")
    parser.add_argument(
        "--converted_tasks",
        default="",
        type=str,
        help="optional converted tasks path; if empty, use a temp file",
    )
    parser.add_argument("--keep_converted", action="store_true", help="keep temp converted file")
    parser.add_argument("--include_challenge_tests", action="store_true")
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument(
        "--mbpp_postprocess_rounds",
        type=int,
        default=0, choices=[0],
        help="Postprocessing rounds (0).",
    )
    args, remainder = parser.parse_known_args()
    setattr(args, "remainder", remainder)
    return args


def main() -> None:
    args = parse_args()
    use_temp = not bool(args.converted_tasks)
    temp_path = ""
    converted_path = args.converted_tasks
    if use_temp:
        fd, temp_path = tempfile.mkstemp(prefix="mbpp_eval_tasks_", suffix=".jsonl")
        os.close(fd)
        converted_path = temp_path

    summary = convert_mbpp_file(
        input_path=args.mbpp_tasks,
        output_path=converted_path,
        include_challenge_tests=args.include_challenge_tests,
        max_samples=args.max_samples,
    )
    print(
        f"[eval_mbpp] converted {summary['converted_total']}/{summary['input_total']} tasks "
        f"to {summary['output']} (skipped={summary['skipped_total']})"
    )

    if summary["skipped_total"]:
        raise SystemExit("MBPP conversion skipped tasks.")
    forwarded = _strip_tasks_arg(list(args.remainder))
    forwarded = _ensure_include_tool_trace(forwarded)
    forwarded = _ensure_postprocess_rounds(forwarded, 0)
    he_args = ["eval_humaneval", "--tasks", converted_path] + forwarded
    old_argv = list(sys.argv)
    try:
        sys.argv = he_args
        eval_humaneval.main()
    finally:
        sys.argv = old_argv
        if use_temp and temp_path and (not args.keep_converted):
            try:
                os.remove(temp_path)
            except OSError:
                pass


if __name__ == "__main__":
    main()
