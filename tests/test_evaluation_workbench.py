"""用合成冻结运行验证比较口径和本机只读工作台。"""

import json
from http.client import HTTPConnection
from threading import Thread

import pytest

from manual_rag.evaluation_compare import compare_runs, load_run
from manual_rag.evaluation_workbench import WorkbenchServer, render_workbench


def _write_run(root, run_id, results, *, config=None, question_text="<script>标注</script>"):
    run = root / run_id
    (run / "traces").mkdir(parents=True)
    metadata = {
        "run_id": run_id, "dataset_version": "fixture-v1", "split": "debug", "scoring_version": 1,
        "format_version": 2, "fact_judgment": {"strategy": "semantic-v1"}, **(config or {}),
    }
    (run / "run.json").write_text(json.dumps(metadata), encoding="utf-8")
    questions, reports = [], []
    for question_id, (passed, elapsed, stages) in results.items():
        question = {"id": question_id, "question": question_text}
        report = {"question_id": question_id, "score": {"passed": passed}, "timings_s": {"total": elapsed}}
        trace = {
            **report, "run_id": run_id,
            "timings_s": {"total": elapsed, **dict.fromkeys(stages, 1)},
            "result": {"answer": f"<b>{run_id} {question_id} 答案</b>"},
            "fact_judgment": {"response": "[true]"} if "fact_judgment" in stages else None,
        }
        questions.append(json.dumps(question) + "\n")
        reports.append(json.dumps(report) + "\n")
        (run / "traces" / f"{question_id}.json").write_text(json.dumps(trace), encoding="utf-8")
    (run / "questions.jsonl").write_text("".join(questions), encoding="utf-8")
    (run / "report.jsonl").write_text("".join(reports), encoding="utf-8")
    return load_run(root, run_id)


@pytest.fixture
def runs(tmp_path):
    before = _write_run(tmp_path, "before", {
        "q1": (False, 2, ("retrieval",)), "q2": (True, 3, ("retrieval", "generation", "fact_judgment")),
    })
    after = _write_run(tmp_path, "after", {
        "q2": (False, 4, ("retrieval", "generation")), "q1": (True, 3, ("retrieval", "generation", "fact_judgment")),
    })
    return before, after


def test_comparison_pairs_question_ids_and_measures_calls(runs):
    """改题序仍按题号配对，未执行的调用阶段不计入。"""
    result = compare_runs(*runs)
    assert result["differences"] == []
    assert result["changes"] == {"improved": ["q1"], "regressed": ["q2"], "unchanged": []}
    assert result["baseline"] == {"total_s": 5, "calls": {"embedding": 2, "generation": 1, "fact_judgment": 1}}
    assert result["experiment"] == {"total_s": 7, "calls": {"embedding": 2, "generation": 2, "fact_judgment": 1}}


@pytest.mark.parametrize(("key", "value", "label"), [
    ("dataset_version", "other", "题集版本"), ("split", "holdout", "分集"),
    ("scoring_version", 2, "评分规则版本"), ("format_version", 1, "评测格式版本"),
    ("fact_judgment", {"strategy": "other"}, "事实判定策略"),
])
def test_comparison_rejects_mismatched_scope(tmp_path, runs, key, value, label):
    """配置口径不一致时仍可查看双方 Trace，页面禁止呈现实验变化。"""
    before, after = runs
    after.config[key] = value
    (after.directory / "run.json").write_text(json.dumps(after.config), encoding="utf-8")
    result = compare_runs(before, after)
    assert result["changes"] is None and label in result["differences"]
    html = render_workbench(tmp_path, "before", "after", "q1")
    assert label in html and "变化统计不可用" in html and "改善 1 题" not in html
    assert "before q1 答案" in html and "after q1 答案" in html


def test_comparison_detects_different_questions_and_annotations(tmp_path, runs):
    """选题范围及同 ID 的题目修订都影响比较。"""
    before, _ = runs
    single = _write_run(tmp_path, "single", {"q1": (False, 2, ("retrieval",))})
    edited = _write_run(tmp_path, "edited", {
        "q1": (False, 2, ("retrieval",)), "q2": (False, 2, ("retrieval",)),
    }, question_text="修改后的原题")
    assert compare_runs(before, single)["differences"] == ["选题范围"]
    assert compare_runs(before, edited)["differences"] == ["题目或标注内容"]


def test_workbench_serves_local_read_only_html(tmp_path, runs):
    """从 HTTP 入口验证双方 Trace、文本转义、本机主机校验和只读操作。"""
    query = "/?baseline=before&experiment=after&question=q1"
    with WorkbenchServer(0, tmp_path) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            with_request = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
            try:
                with_request.request("GET", query)
                response = with_request.getresponse()
                page = response.read().decode()
                assert response.status == 200 and response.getheader("Cache-Control") == "no-store"
                assert "改善 1 题 · 退化 1 题" in page
                assert "累计耗时 +2.00 秒" in page and "调用量变化 +1 次" in page
                assert "&lt;script&gt;标注" in page and "<script>标注" not in page
                assert "&lt;b&gt;before q1 答案&lt;/b&gt;" in page
                assert "&lt;b&gt;after q1 答案&lt;/b&gt;" in page
                with_request.request("GET", query, headers={"Host": "external.example"})
                response = with_request.getresponse()
                assert response.status == 403
                response.read()
                with_request.request("POST", query)
                response = with_request.getresponse()
                assert response.status == 501
                response.read()
            finally:
                with_request.close()
        finally:
            server.shutdown()
            worker.join()


def test_legacy_runs_with_unrecorded_scoring_are_viewable(tmp_path, runs):
    """两次旧运行都缺版本时保留可读性，停止计算无从确认口径的实验变化。"""
    before, after = runs
    for run in runs:
        run.config.pop("scoring_version")
        (run.directory / "run.json").write_text(json.dumps(run.config), encoding="utf-8")
    comparison = compare_runs(before, after)
    assert comparison["changes"] is None
    assert comparison["differences"] == ["评分规则版本未记录"]
    html = render_workbench(tmp_path, "before", "after", "q1")
    assert "评分规则版本未记录" in html and "after q1 答案" in html


def test_missing_trace_leaves_call_count_unavailable(runs):
    """调用量缺少原始证据时不以零次代替。"""
    before, after = runs
    (after.directory / "traces" / "q1.json").unlink()
    result = compare_runs(before, after)
    assert result["changes"]["improved"] == ["q1"]
    assert result["experiment"]["calls"] is None
