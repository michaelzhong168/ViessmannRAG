"""在本地读取冻结运行并按题号对照评测结果。"""

import json
from dataclasses import dataclass
from pathlib import Path

from manual_rag.question_set import is_identifier


@dataclass
class EvaluationRun:
    """一份本地运行及其冻结题目、逐题结果。"""

    directory: Path
    config: dict
    questions: dict[str, dict]
    report: dict[str, dict]

    def trace(self, question_id: str) -> dict:
        """从运行的 Trace 目录读取已知题目。"""
        if question_id not in self.questions or not is_identifier(question_id):
            raise ValueError("题目不在所选运行中")
        record = json.loads((self.directory / "traces" / f"{question_id}.json").read_bytes())
        if record["question_id"] != question_id or record["run_id"] != self.config["run_id"]:
            raise ValueError("Trace 标识与所选运行或题目不符")
        return record


def load_run(runs: Path, run_id: str) -> EvaluationRun:
    """读取指定运行。格式或题号不完整时抛出异常。"""
    if not is_identifier(run_id):
        raise ValueError("运行 ID 须为小写 ASCII 标识符")
    directory = runs / run_id
    config = json.loads((directory / "run.json").read_bytes())
    if config["run_id"] != run_id or config["format_version"] not in (1, 2):
        raise ValueError("运行标识或格式无效")
    questions = _load_rows(directory / "questions.jsonl", "id")
    report = _load_rows(directory / "report.jsonl", "question_id")
    if not questions or questions.keys() != report.keys():
        raise ValueError("逐题报告与冻结题目不匹配")
    return EvaluationRun(directory, config, questions, report)


def _load_rows(path: Path, id_key: str) -> dict[str, dict]:
    rows = {}
    for row in map(json.loads, path.read_bytes().splitlines()):
        row_id = row[id_key]
        if not is_identifier(row_id) or row_id in rows:
            raise ValueError(f"{path.name} 含无效或重复标识")
        rows[row_id] = row
    return rows


def _metrics(run: EvaluationRun) -> dict:
    total_s = sum(row["timings_s"]["total"] for row in run.report.values())
    calls = dict.fromkeys(("embedding", "generation", "fact_judgment"), 0)
    try:
        for question_id in run.report:
            trace = run.trace(question_id)
            timings = trace["timings_s"]
            calls["embedding"] += int("retrieval" in timings)
            calls["generation"] += int("generation" in timings)
            calls["fact_judgment"] += int(trace.get("fact_judgment") is not None)
    except (OSError, ValueError, KeyError, TypeError):
        calls = None
    return {"total_s": total_s, "calls": calls}


def compare_runs(baseline: EvaluationRun, experiment: EvaluationRun) -> dict:
    """对同题同评分口径计算变化。返回差异、题号分组和两个运行的指标。"""
    before, after = baseline.config, experiment.config
    differences = []
    for key, label in (
        ("dataset_version", "题集版本"), ("split", "分集"),
        ("scoring_version", "评分规则版本"), ("format_version", "评测格式版本"),
    ):
        if before.get(key) != after.get(key):
            differences.append(label)
    if before.get("scoring_version") is None and after.get("scoring_version") is None:
        differences.append("评分规则版本未记录")
    if before.get("fact_judgment", {}).get("strategy") != after.get("fact_judgment", {}).get("strategy"):
        differences.append("事实判定策略")
    if baseline.questions.keys() != experiment.questions.keys():
        differences.append("选题范围")
    elif baseline.questions != experiment.questions:
        differences.append("题目或标注内容")

    changes = None
    if not differences:
        changes = {"improved": [], "regressed": [], "unchanged": []}
        for question_id in sorted(baseline.questions):
            old_pass = baseline.report[question_id]["score"]["passed"]
            new_pass = experiment.report[question_id]["score"]["passed"]
            status = "unchanged"
            if old_pass != new_pass:
                status = "improved" if new_pass else "regressed"
            changes[status].append(question_id)

    return {
        "differences": differences,
        "changes": changes,
        "baseline": _metrics(baseline),
        "experiment": _metrics(experiment),
    }
