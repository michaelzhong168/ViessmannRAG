"""通过本机浏览器查看冻结评测运行和逐题 Trace。"""

import argparse
import json
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

from manual_rag.evaluation import DEFAULT_RUNS
from manual_rag.evaluation_compare import EvaluationRun, compare_runs, load_run
from manual_rag.question_set import is_identifier

_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f4f6f5;color:#162a27;font:15px/1.55 system-ui,sans-serif}
main{max-width:1280px;margin:auto;padding:36px clamp(16px,4vw,56px)}
h1{font-size:32px;letter-spacing:-.04em;margin:0 0 22px}h2{margin-top:28px;font-size:20px}
form,.panel{background:white;border:1px solid #d6dfdc;border-radius:12px;padding:16px;margin:12px 0}
form,.columns{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
label{display:block;font-weight:650}select,button{padding:8px;margin-top:4px;width:100%;font:inherit}
button{width:auto;background:#125749;color:white;border:0;border-radius:6px;padding-inline:16px;cursor:pointer}
small{color:#485d58}a{color:#125749}dt{color:#485d58}dd{margin:0 0 8px;overflow-wrap:anywhere}
dl{margin:0}.warning{border-left:4px solid #a76017;padding-left:12px;color:#74410e}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;background:white;text-align:left}
th,td{padding:8px 12px;border-bottom:1px solid #d6dfdc;vertical-align:top}
th{color:#485d58}td:nth-child(n+3){white-space:nowrap}tr[aria-current=true]{background:#def1e8}
pre{max-height:580px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}
summary{cursor:pointer;font-weight:650}summary+pre{border-top:1px solid #d6dfdc;padding-top:10px}
@media(max-width:700px){form,.columns{grid-template-columns:1fr}main{padding-top:20px}}
"""


def _html(content: str) -> str:
    return (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>评测工作台</title><style>{_STYLE}</style>'
        f'<main><h1>评测工作台</h1>{content}</main></html>'
    )


def _selection(run_ids: list[str], baseline_id: str, experiment_id: str) -> str:
    def options(selected: str) -> str:
        values = [('<option value="">选择运行</option>')]
        for run_id in run_ids:
            marker = " selected" if run_id == selected else ""
            values.append(f'<option{marker}>{escape(run_id)}</option>')
        return "".join(values)

    return (
        '<form method="get">'
        f'<label>基线运行<select name="baseline" required>{options(baseline_id)}</select></label>'
        f'<label>实验运行<select name="experiment" required>{options(experiment_id)}</select></label>'
        '<div><button>对照运行</button></div></form>'
    )


def _run_card(title: str, run: EvaluationRun, metrics: dict) -> str:
    config = run.config
    calls = metrics["calls"]
    call_text = "不可用"
    if calls is not None:
        call_text = f'{sum(calls.values())} 次（向量 {calls["embedding"]}／生成 {calls["generation"]}／事实 {calls["fact_judgment"]}）'
    fields = (
        ("运行 ID", config["run_id"]),
        ("题集版本", config.get("dataset_version") or "未记录"),
        ("分集", config.get("split") or "未记录"),
        ("评分规则版本", config.get("scoring_version") or "未记录"),
        ("提示词", config.get("answer_prompt_variant") or "未记录"),
        ("完成题数", len(run.report)),
        ("累计耗时", f'{metrics["total_s"]:.2f} 秒'),
        ("应用调用", call_text),
    )
    items = "".join(f"<dt>{label}</dt><dd>{escape(str(value))}</dd>" for label, value in fields)
    return f'<section class="panel"><h2>{title}</h2><dl>{items}</dl></section>'


def _question_rows(before: EvaluationRun, after: EvaluationRun, changes: dict | None, selected: str) -> str:
    labels = {}
    if changes is not None:
        for key, label in (("improved", "改善"), ("regressed", "退化"), ("unchanged", "通过状态持平")):
            labels.update(dict.fromkeys(changes[key], label))

    def status(run: EvaluationRun, question_id: str) -> str:
        row = run.report.get(question_id)
        if row is None:
            return "—"
        passed = row["score"]["passed"]
        elapsed = row["timings_s"]["total"]
        return f'{"通过" if passed else "失败"} · {elapsed:.2f} 秒'

    rows = []
    for question_id in sorted(before.questions.keys() | after.questions.keys()):
        query = urlencode({
            "baseline": before.config["run_id"], "experiment": after.config["run_id"], "question": question_id,
        })
        question = before.questions.get(question_id) or after.questions[question_id]
        marker = ' aria-current="true"' if question_id == selected else ""
        rows.append(
            f'<tr{marker}><td><a href="?{escape(query)}#trace">{escape(question_id)}</a></td>'
            f'<td>{escape(question["question"])}</td>'
            f'<td>{status(before, question_id)}</td><td>{status(after, question_id)}</td>'
            f'<td>{labels.get(question_id, "—")}</td></tr>'
        )
    return (
        '<div class="scroll"><table><thead><tr><th>题号</th><th>问题</th><th>基线</th>'
        '<th>实验</th><th>变化</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>'
    )


def _trace_card(title: str, run: EvaluationRun, question_id: str) -> str:
    try:
        trace = run.trace(question_id)
        answer = trace["result"]["answer"]
        raw = json.dumps(trace, ensure_ascii=False, indent=2)
        content = f'<p>{escape(answer)}</p><details open><summary>完整 Trace</summary><pre>{escape(raw)}</pre></details>'
    except (OSError, ValueError, KeyError, TypeError):
        content = "<p>该运行的题目 Trace 不可用。</p>"
    return f'<section class="panel"><h3>{title}</h3>{content}</section>'


def render_workbench(runs: Path, baseline_id: str, experiment_id: str, question_id: str) -> str:
    """渲染 GET 页面。只从运行目录读取配置、逐题报告与 Trace。"""
    run_ids = sorted(
        (path.name for path in runs.iterdir()
         if is_identifier(path.name) and (path / "run.json").is_file()),
    ) if runs.is_dir() else []
    page = _selection(run_ids, baseline_id, experiment_id)
    if not baseline_id or not experiment_id:
        return _html(page)
    before = load_run(runs, baseline_id)
    after = load_run(runs, experiment_id)
    result = compare_runs(before, after)
    page += (
        '<div class="columns">' + _run_card("基线", before, result["baseline"])
        + _run_card("实验", after, result["experiment"]) + '</div>'
        '<small>应用调用按进入各模型阶段计数。累计耗时为逐题端到端耗时之和。</small>'
    )
    changes = result["changes"]
    if changes is None:
        page += f'<p class="warning">口径差异：{escape("、".join(result["differences"]))}。变化统计不可用。</p>'
    else:
        delta_s = result["experiment"]["total_s"] - result["baseline"]["total_s"]
        old_calls, new_calls = result["baseline"]["calls"], result["experiment"]["calls"]
        delta_calls = "不可用"
        if old_calls is not None and new_calls is not None:
            delta_calls = f'{sum(new_calls.values()) - sum(old_calls.values()):+d} 次'
        page += (
            f'<p>改善 {len(changes["improved"])} 题 · 退化 {len(changes["regressed"])} 题'
            f' · 累计耗时 {delta_s:+.2f} 秒 · 调用量变化 {delta_calls}</p>'
        )
    page += _question_rows(before, after, changes, question_id)
    if question_id:
        page += (
            f'<h2 id="trace">{escape(question_id)} 的逐题 Trace</h2><div class="columns">'
            + _trace_card("基线", before, question_id) + _trace_card("实验", after, question_id) + '</div>'
        )
    return _html(page)


class WorkbenchServer(ThreadingHTTPServer):
    """只监听 IPv4 回环的本机工作台。"""

    def __init__(self, port: int, runs: Path) -> None:
        self.runs = runs
        super().__init__(("127.0.0.1", port), _WorkbenchHandler)


class _WorkbenchHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        server = self.server
        if self.headers.get("Host") not in (f"127.0.0.1:{server.server_port}", f"localhost:{server.server_port}"):
            self.send_error(403)
            return
        url = urlsplit(self.path)
        if url.path != "/":
            self.send_error(404)
            return
        params = parse_qs(url.query)
        try:
            html = render_workbench(
                server.runs, *(params.get(key, [""])[0] for key in ("baseline", "experiment", "question"))
            )
            status = 200
        except (OSError, ValueError, KeyError, TypeError):
            html = _html('<p>无法读取所选运行。<a href="/">重新选择运行</a></p>')
            status = 400
        contents = html.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(contents)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; "
                         "form-action 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(contents)


def main() -> None:
    """启动本机只读 HTTP 工作台，按 Ctrl+C 退出。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--port", type=int, default=8765)
    options = parser.parse_args()
    with WorkbenchServer(options.port, options.runs) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
