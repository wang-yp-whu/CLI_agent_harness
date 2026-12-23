"""Build a verified, split-frozen coding benchmark from open-source HumanEvalPack & QuixBugs."""

from __future__ import annotations

import json
import random
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.eval.verifier import verify_workspace

RAW_DIR = ROOT / "benchmarks" / "raw"
TASKS_DIR = ROOT / "benchmarks" / "tasks"
MANIFEST_PATH = ROOT / "benchmarks" / "manifest.json"

_BUG_TYPE_TO_CATEGORY = {
    "missing logic": "missing_or_excess_logic",
    "excess logic": "missing_or_excess_logic",
    "operator misuse": "operator_and_boundary",
    "value misuse": "operator_and_boundary",
    "variable misuse": "variable_and_call_fix",
    "function misuse": "variable_and_call_fix",
}


def _indent_docstring(docstring: str) -> str:
    body = docstring.strip("\n")
    if not body:
        return ""
    lines = ['    """']
    for line in body.splitlines():
        lines.append(f"    {line}" if line.strip() else "")
    lines.append('    """')
    return "\n".join(lines) + "\n"


def _build_humaneval_source(row: dict[str, object], solution_key: str) -> str:
    declaration = str(row["declaration"])
    docstring = str(row.get("docstring", ""))
    solution = str(row[solution_key])
    doc_block = _indent_docstring(docstring)
    if not declaration.endswith("\n"):
        declaration += "\n"
    if not solution.endswith("\n"):
        solution += "\n"
    return f"{declaration}{doc_block}{solution}"


def _wrap_humaneval_test(entry_point: str, test_body: str, test_setup: str = "") -> str:
    lines = [
        f"from solution import {entry_point}",
        "",
    ]
    if test_setup.strip():
        lines.append(test_setup.strip())
        lines.append("")
    # Strip trailing direct call `check(entry_point)` and expose as a clean pytest function.
    cleaned = re.sub(rf"^\s*check\s*\(\s*{re.escape(entry_point)}\s*\)\s*$", "", test_body, flags=re.MULTILINE)
    lines.append(cleaned.strip())
    lines.append("")
    lines.append(f"def test_{entry_point}():")
    lines.append(f"    check({entry_point})")
    lines.append("")
    return "\n".join(lines)


def _humaneval_difficulty(row: dict[str, object]) -> str:
    sol_lines = len([line for line in str(row["canonical_solution"]).splitlines() if line.strip()])
    test_asserts = str(row["test"]).count("assert ")
    if sol_lines <= 6 and test_asserts <= 6:
        return "easy"
    if sol_lines >= 14 or test_asserts >= 12:
        return "hard"
    return "medium"


def _collect_humaneval_candidates() -> list[tuple[dict[str, object], dict[str, str]]]:
    src = RAW_DIR / "humanevalpack_python.jsonl"
    candidates: list[tuple[dict[str, object], dict[str, str]]] = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        entry_point = str(row["entry_point"])
        bug_type = str(row.get("bug_type", ""))
        category = _BUG_TYPE_TO_CATEGORY.get(bug_type)
        if not category:
            continue
        numeric_id = str(row["task_id"]).split("/")[-1]
        task_id = f"hef_py_{int(numeric_id):03d}"
        buggy_src = _build_humaneval_source(row, "buggy_solution")
        canon_src = _build_humaneval_source(row, "canonical_solution")
        pub_test = _wrap_humaneval_test(entry_point, str(row["example_test"]), str(row.get("test_setup", "")))
        hid_test = _wrap_humaneval_test(entry_point, str(row["test"]), str(row.get("test_setup", "")))
        prompt = (
            f"工作区中的 `solution.py` 包含函数 `{entry_point}`，但当前实现存在缺陷（失败表现：{row.get('failure_symptoms', 'incorrect output')}）。\n"
            f"请阅读 `solution.py` 中的函数签名与文档说明，以及 `test_public.py` 中的公开示例测试，"
            f"定位并修复 `solution.py` 中的所有 bug（不要修改测试文件），然后运行 `run_tests` 验证。"
        )
        task_dict: dict[str, object] = {
            "task_id": task_id,
            "source": "bigcode/humanevalpack",
            "category": category,
            "difficulty": _humaneval_difficulty(row),
            "split": "",
            "prompt": prompt,
            "files": {"solution.py": buggy_src},
            "public_tests": {"test_public.py": pub_test},
            "hidden_tests": {"test_hidden.py": hid_test},
            "max_rounds": 8,
            "timeout_seconds": 10,
            "metadata": {
                "original_task_id": row["task_id"],
                "entry_point": entry_point,
                "bug_type": bug_type,
                "failure_symptoms": row.get("failure_symptoms", ""),
            },
        }
        candidates.append((task_dict, {"solution.py": canon_src}))
    return candidates


def _quixbugs_test_code(algo: str, cases: list[list[object]]) -> str:
    payload = json.dumps(cases, ensure_ascii=False)
    return (
        "import json\n"
        "import pytest\n"
        f"from {algo} import {algo}\n\n"
        f"CASES = json.loads({payload!r})\n\n"
        "@pytest.mark.parametrize('args,expected', CASES)\n"
        f"def test_{algo}(args, expected):\n"
        f"    assert {algo}(*args) == expected\n"
    )


def _collect_quixbugs_candidates() -> list[tuple[dict[str, object], dict[str, str]]]:
    qb_root = RAW_DIR / "QuixBugs"
    prog_dir = qb_root / "python_programs"
    corr_dir = qb_root / "correct_python_programs"
    json_dir = qb_root / "json_testcases"
    candidates: list[tuple[dict[str, object], dict[str, str]]] = []

    for json_file in sorted(json_dir.glob("*.json")):
        algo = json_file.stem
        buggy_file = prog_dir / f"{algo}.py"
        canon_file = corr_dir / f"{algo}.py"
        if not buggy_file.is_file() or not canon_file.is_file():
            continue
        cases = [json.loads(line) for line in json_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(cases) < 3:
            continue

        buggy_src = buggy_file.read_text(encoding="utf-8")
        canon_src = canon_file.read_text(encoding="utf-8")
        pub_cases = cases[:2]
        pub_test = _quixbugs_test_code(algo, pub_cases)
        hid_test = _quixbugs_test_code(algo, cases)

        lines_count = len([line for line in canon_src.splitlines() if line.strip() and not line.strip().startswith("#")])
        difficulty = "easy" if lines_count <= 14 else "hard" if lines_count >= 26 else "medium"
        prompt = (
            f"工作区中的 `{algo}.py` 实现了经典算法 `{algo}`，但存在隐藏的代码缺陷。\n"
            f"请阅读 `{algo}.py` 和公开测试 `test_public.py`，定位并修复 `{algo}.py` 中的缺陷（注意边界条件与终止条件，不要修改测试文件），"
            f"然后调用 `run_tests` 验证通过。"
        )
        task_dict: dict[str, object] = {
            "task_id": f"quix_{algo}",
            "source": "jkoppel/QuixBugs",
            "category": "algorithm_debug",
            "difficulty": difficulty,
            "split": "",
            "prompt": prompt,
            "files": {f"{algo}.py": buggy_src},
            "public_tests": {"test_public.py": pub_test},
            "hidden_tests": {"test_hidden.py": hid_test},
            "max_rounds": 8,
            "timeout_seconds": 8,
            "metadata": {
                "original_task_id": algo,
                "total_testcases": len(cases),
                "public_testcases": len(pub_cases),
            },
        }
        candidates.append((task_dict, {f"{algo}.py": canon_src}))
    return candidates


def _sanity_check(task: dict[str, object], canonical_files: dict[str, str]) -> bool:
    """Guarantee buggy fails hidden verifier while canonical passes both public & hidden."""
    with tempfile.TemporaryDirectory(prefix="bench-check-") as tmp:
        buggy_dir = Path(tmp) / "buggy"
        canon_dir = Path(tmp) / "canon"
        buggy_dir.mkdir()
        canon_dir.mkdir()
        for rel, content in dict(task["files"]).items():
            (buggy_dir / rel).write_text(str(content), encoding="utf-8")
        for rel, content in canonical_files.items():
            (canon_dir / rel).write_text(str(content), encoding="utf-8")

        pub_tests = dict(task["public_tests"])
        hid_tests = dict(task["hidden_tests"])

        # Canonical must pass both public and hidden quickly.
        canon_pub = verify_workspace(canon_dir, pub_tests, backend="subprocess", timeout_seconds=5)
        if not canon_pub.passed:
            return False
        canon_hid = verify_workspace(canon_dir, hid_tests, backend="subprocess", timeout_seconds=5)
        if not canon_hid.passed:
            return False

        # Buggy must fail hidden verifier (otherwise the bug isn't observable).
        buggy_hid = verify_workspace(buggy_dir, hid_tests, backend="subprocess", timeout_seconds=4)
        if buggy_hid.passed:
            return False
    return True


def _stratified_select_and_split(verified: list[dict[str, object]]) -> list[dict[str, object]]:
    """Select 80 balanced tasks (20 per category) and assign frozen 40/15/15/30 splits."""
    rng = random.Random(42)
    by_cat: dict[str, list[dict[str, object]]] = defaultdict(list)
    for task in verified:
        by_cat[str(task["category"])].append(task)

    # Target per category: 20 tasks -> 8 evolution, 3 probe, 3 regression, 6 held_out (total 80)
    split_plan = ["evolution"] * 8 + ["probe"] * 3 + ["regression"] * 3 + ["held_out"] * 6
    selected: list[dict[str, object]] = []

    for cat in (
        "missing_or_excess_logic",
        "operator_and_boundary",
        "variable_and_call_fix",
        "algorithm_debug",
    ):
        pool = list(by_cat[cat])
        # Sort by difficulty then deterministic shuffle inside difficulty to keep difficulty balance.
        by_diff: dict[str, list[dict[str, object]]] = defaultdict(list)
        for item in pool:
            by_diff[str(item["difficulty"])].append(item)
        for items in by_diff.values():
            items.sort(key=lambda x: str(x["task_id"]))
            rng.shuffle(items)

        # Interleave difficulties so all splits receive easy/medium/hard evenly.
        ordered: list[dict[str, object]] = []
        diff_order = ["easy", "medium", "hard"]
        while len(ordered) < min(20, len(pool)):
            progressed = False
            for d in diff_order:
                if by_diff[d] and len(ordered) < 20:
                    ordered.append(by_diff[d].pop(0))
                    progressed = True
            if not progressed:
                break

        if len(ordered) < 20:
            raise RuntimeError(f"类别 {cat} 校验通过题数不足 20（仅 {len(ordered)} 题）。")

        # Round-robin assign across splits to balance difficulty within every split.
        buckets: dict[str, list[dict[str, object]]] = defaultdict(list)
        targets = [("evolution", 8), ("probe", 3), ("regression", 3), ("held_out", 6)]
        idx = 0
        for item in ordered:
            while len(buckets[targets[idx][0]]) >= targets[idx][1]:
                idx = (idx + 1) % len(targets)
            split_name = targets[idx][0]
            item["split"] = split_name
            buckets[split_name].append(item)
            idx = (idx + 1) % len(targets)

        for split_name in ("evolution", "probe", "regression", "held_out"):
            selected.extend(buckets[split_name])

    assert len(selected) == 80
    return selected


def main() -> int:
    candidates = _collect_humaneval_candidates() + _collect_quixbugs_candidates()
    print(f"Total raw candidates: {len(candidates)}", flush=True)

    verified: list[dict[str, object]] = []
    skipped = 0
    for idx, (task, canon) in enumerate(candidates, start=1):
        if _sanity_check(task, canon):
            verified.append(task)
        else:
            skipped += 1
        if idx % 25 == 0 or idx == len(candidates):
            print(f"Sanity checked {idx}/{len(candidates)} -> verified={len(verified)}, skipped={skipped}", flush=True)

    selected = _stratified_select_and_split(verified)
    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    for old in TASKS_DIR.glob("*.json"):
        old.unlink()

    manifest_entries: list[dict[str, object]] = []
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for task in selected:
        task_id = str(task["task_id"])
        rel = f"tasks/{task_id}.json"
        (TASKS_DIR / f"{task_id}.json").write_text(
            json.dumps(task, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        manifest_entries.append({
            "task_id": task_id,
            "source": task["source"],
            "category": task["category"],
            "difficulty": task["difficulty"],
            "split": task["split"],
            "path": rel,
        })
        counts[str(task["split"])][str(task["category"])] += 1

    manifest = {
        "version": 1,
        "seed": 42,
        "sources": ["bigcode/humanevalpack", "jkoppel/QuixBugs"],
        "total_tasks": len(selected),
        "split_counts": {k: dict(v) for k, v in counts.items()},
        "tasks": manifest_entries,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Frozen benchmark written to:", MANIFEST_PATH)
    print(json.dumps(manifest["split_counts"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
