#!/usr/bin/env python3
"""Local calendar for msmodeling nightly logs."""

from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
TRACKING_PATH = Path(os.environ.get("NIGHTLY_BOARD_TRACKING", ROOT / "tracking.json"))
LOG_DIR = Path(os.environ.get("NIGHTLY_BOARD_LOG_DIR", "/tmp"))
ARCHIVE_DIR = Path(
    os.environ.get("NIGHTLY_BOARD_ARCHIVE", ROOT / "public" / "data" / "day")
)
LOG_NAME = re.compile(r"^nightly-(?P<label>.+)-(?P<ymd>\d{8})-(?P<hhmm>\d{4})\.log$")
EXIT_RE = re.compile(
    r"Nightly exit=(\d+): passed=(\d+) failed=(\d+) errors=(\d+) duration=(\d+)s"
)
COV_RE = re.compile(r"Coverage gate (passed|failed): line=([0-9.]+)% branch=([0-9.]+)%")
FAILED_RE = re.compile(r"Failed: (.+)$")
BEIJING = timezone(timedelta(hours=8))
HOST = os.environ.get("NIGHTLY_BOARD_HOST", "0.0.0.0")
PORT = int(os.environ.get("NIGHTLY_BOARD_PORT", "8766"))
ISSUE_CACHE: dict[int, tuple[float, dict]] = {}
REPO = "Ascend/msmodeling"


def log_file(name: str) -> Path | None:
    """A nightly log in LOG_DIR. Rejects any other path."""
    if name != Path(name).name or LOG_NAME.match(name) is None:
        return None
    path = LOG_DIR / name
    if not path.is_file():
        return None
    return path


def beijing_today() -> str:
    return datetime.now(BEIJING).date().isoformat()


def beijing_stamp(value: str) -> str:
    text = value.strip()
    if not text:
        return ""
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text[:16]
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(BEIJING).strftime("%Y-%m-%d %H:%M")


def load_tracking() -> dict:
    if not TRACKING_PATH.is_file():
        return {"runs": {}}
    payload = json.loads(TRACKING_PATH.read_text(encoding="utf-8"))
    payload.setdefault("runs", {})
    return payload


def refine_error(text: str, node_id: str, fallback: str) -> str:
    lines = text.splitlines()
    marker = f"FAILED {node_id} - "
    for index, line in enumerate(lines):
        if marker not in line:
            continue
        window = lines[index : index + 80]
        for candidate in window:
            if "ValueError:" in candidate:
                snippet = candidate.split("ValueError:", 1)[1].strip()
                snippet = snippet.replace("[non-benchmark]", "").strip()
                if len(snippet) > 500:
                    snippet = snippet[:500] + "…"
                return f"ValueError: {snippet}"
        matched = line.split(marker, 1)[1].strip()
        if len(matched) > 500:
            matched = matched[:500] + "…"
        return matched
    return fallback


def parse_failed(line: str) -> dict:
    body = line.split("Failed: ", 1)[1].strip()
    parts = [part.strip() for part in body.split(" | ")]
    fields = {}
    for part in parts[1:]:
        if "=" in part:
            key, value = part.split("=", 1)
            fields[key] = value.strip()
    error = fields.get("error", "")
    if len(error) > 500:
        error = error[:500] + "…"
    return {
        "node_id": parts[0],
        "status": fields.get("status", ""),
        "commit": fields.get("commit", ""),
        "author": fields.get("author", ""),
        "subject": fields.get("subject", ""),
        "error": error,
    }


def parse_log(path: Path) -> dict | None:
    match = LOG_NAME.match(path.name)
    if match is None:
        return None
    label = match.group("label")
    branch = label
    ymd = match.group("ymd")
    date = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"
    text = path.read_text(encoding="utf-8", errors="replace")
    exit_match = None
    coverage = None
    failures = []
    for line in text.splitlines():
        found = EXIT_RE.search(line)
        if found:
            exit_match = found
        cov = COV_RE.search(line)
        if cov:
            coverage = {
                "gate": cov.group(1),
                "line": float(cov.group(2)),
                "branch": float(cov.group(3)),
            }
        if "Failed: " in line and "status=" in line:
            failure = parse_failed(line)
            failure["error"] = refine_error(text, failure["node_id"], failure["error"])
            failures.append(failure)
    if exit_match is None:
        return None
    exit_code = int(exit_match.group(1))
    return {
        "log": path.name,
        "label": label,
        "branch": branch,
        "date": date,
        "started": f"{date} {match.group('hhmm')[:2]}:{match.group('hhmm')[2:]}",
        "exit_code": exit_code,
        "passed": int(exit_match.group(2)),
        "failed": int(exit_match.group(3)),
        "errors": int(exit_match.group(4)),
        "duration_sec": int(exit_match.group(5)),
        "coverage": coverage,
        "failures": failures,
    }


def archive_dir() -> Path:
    """Day snapshots already published. /tmp only keeps the latest logs."""
    if ARCHIVE_DIR.is_dir():
        return ARCHIVE_DIR
    sibling = Path.home() / "nightly-board-publisher" / "tools" / "nightly_board" / "public" / "data" / "day"
    return sibling


def archived_runs() -> list[dict]:
    directory = archive_dir()
    if not directory.is_dir():
        return []
    runs = []
    for path in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for run in payload.get("runs") or []:
            if isinstance(run, dict) and run.get("log") and run.get("date"):
                runs.append(run)
    return runs


def load_runs() -> list[dict]:
    tracking = load_tracking()["runs"]
    by_log: dict[str, dict] = {}
    for run in archived_runs():
        by_log[str(run["log"])] = run
    for path in sorted(LOG_DIR.glob("nightly-*.log")):
        run = parse_log(path)
        if run is None:
            continue
        previous = by_log.get(path.name) or {}
        extra = tracking.get(path.name) or {}
        run["commit"] = extra.get("commit") or previous.get("commit") or ""
        run["ci_miss_reason"] = extra.get("ci_miss_reason") or previous.get("ci_miss_reason") or ""
        numbers = extra.get("issues")
        if numbers:
            run["issue_numbers"] = [int(item) for item in numbers]
        else:
            run["issue_numbers"] = [int(item) for item in previous.get("issue_numbers") or []]
        by_log[path.name] = run
    return list(by_log.values())


def issue_state(number: int) -> dict:
    now = datetime.now(timezone.utc).timestamp()
    cached = ISSUE_CACHE.get(number)
    if cached and now - cached[0] < 60:
        return cached[1]
    try:
        completed = subprocess.run(
            ["gitcode", "issue", "view", str(number), "-R", REPO, "--json"],
            check=False,
            text=True,
            capture_output=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        payload = {
            "number": number,
            "state": "unknown",
            "closed": None,
            "title": "",
            "html_url": f"https://gitcode.com/{REPO}/issues/{number}",
            "assignees": [],
            "error": str(exc),
        }
        ISSUE_CACHE[number] = (now, payload)
        return payload
    if completed.returncode != 0:
        payload = {
            "number": number,
            "state": "unknown",
            "closed": None,
            "title": "",
            "html_url": f"https://gitcode.com/{REPO}/issues/{number}",
            "assignees": [],
            "error": (completed.stderr or completed.stdout or "gitcode issue view failed")[:300],
        }
        ISSUE_CACHE[number] = (now, payload)
        return payload
    data = json.loads(completed.stdout)
    state = data.get("state") or "unknown"
    payload = {
        "number": number,
        "state": state,
        "closed": state == "closed",
        "title": data.get("title") or "",
        "html_url": data.get("html_url") or f"https://gitcode.com/{REPO}/issues/{number}",
        "assignees": [item.get("login") for item in data.get("assignees") or [] if item.get("login")],
        "created_at": beijing_stamp(data.get("created_at") or ""),
        "error": "",
    }
    ISSUE_CACHE[number] = (now, payload)
    return payload


def issue_first_seen(runs: list[dict]) -> dict[int, str]:
    first_seen: dict[int, str] = {}
    for run in runs:
        for number in run["issue_numbers"]:
            seen = first_seen.get(number)
            if seen is None or run["date"] < seen:
                first_seen[number] = run["date"]
    return first_seen


def failure_key(run: dict, failure: dict) -> tuple[str, str, str]:
    """Same branch, case, and attributed commit. Another branch stays a separate incident."""
    return (run.get("branch") or "", failure.get("node_id") or "", failure.get("commit") or "")


def failure_history(runs: list[dict]) -> dict[str, dict]:
    """Earliest date and linked issues for each branch, failed node, and root-cause commit."""
    first_seen: dict[tuple[str, str, str], str] = {}
    issues: dict[tuple[str, str, str], list[int]] = {}
    for run in runs:
        for failure in run.get("failures") or []:
            key = failure_key(run, failure)
            if not key[1]:
                continue
            seen = first_seen.get(key)
            if seen is None or run["date"] < seen:
                first_seen[key] = run["date"]
            linked = issues.setdefault(key, [])
            for number in run.get("issue_numbers") or []:
                if number not in linked:
                    linked.append(number)
    return {"first_seen": first_seen, "issues": issues}


def repeat_kind_for(introduced: str, run_date: str) -> str:
    previous_date = (datetime.fromisoformat(run_date).date() - timedelta(days=1)).isoformat()
    return "previous_day" if introduced == previous_date else "historical"


def annotate_repeated_failures(run: dict, history: dict[str, dict]) -> dict:
    """Mark a failed node that already failed on an earlier day.

    A later log often leaves ``issues`` empty. The issue filed for that same
    node stays attached, so the day is not shown as untracked.
    """
    run = dict(run)
    failures = []
    inherited: list[int] = []
    for failure in run.get("failures") or []:
        item = dict(failure)
        key = failure_key(run, item)
        introduced = history["first_seen"].get(key)
        if key[1] and introduced and introduced < run["date"]:
            item["first_seen_date"] = introduced
            item["repeat_kind"] = repeat_kind_for(introduced, run["date"])
            for number in history["issues"].get(key, []):
                if number not in inherited:
                    inherited.append(number)
        failures.append(item)
    run["failures"] = failures
    if not run.get("issue_numbers") and inherited:
        run["issue_numbers"] = inherited
    return run


def attach_issues(run: dict, first_seen: dict[int, str] | None = None) -> dict:
    issues = []
    previous_date = (datetime.fromisoformat(run["date"]).date() - timedelta(days=1)).isoformat()
    for number in run["issue_numbers"]:
        issue = dict(issue_state(number))
        introduced = (first_seen or {}).get(number)
        if introduced and introduced < run["date"]:
            issue["first_seen_date"] = introduced
            issue["repeat_kind"] = "previous_day" if introduced == previous_date else "historical"
        issues.append(issue)
    if not issues:
        loop = "未建 issue"
    elif all(item["closed"] is True for item in issues):
        loop = "已闭环"
    elif any(item["closed"] is False for item in issues):
        loop = "未闭环"
    else:
        loop = "状态未知"
    run = dict(run)
    run["issues"] = issues
    run["loop"] = loop
    return run


def run_status(run: dict) -> str:
    code = run["exit_code"]
    if code == 0 and run["failed"] == 0 and run["errors"] == 0:
        return "pass"
    if code == 124:
        return "timeout"
    return "fail"


def day_branches(runs: list[dict]) -> list[dict]:
    """Latest run of each branch decides that branch's status for the day."""
    latest: dict[str, dict] = {}
    for run in runs:
        current = latest.get(run["branch"])
        if current is None or run["started"] > current["started"]:
            latest[run["branch"]] = run
    names = sorted(latest, key=lambda name: (name != "master", name))
    return [
        {
            "branch": name,
            "status": run_status(latest[name]),
            "failed": latest[name]["failed"],
        }
        for name in names
    ]


def day_status(runs: list[dict]) -> str:
    statuses = [item["status"] for item in day_branches(runs)]
    if "fail" in statuses:
        return "fail"
    if "timeout" in statuses:
        return "timeout"
    return "pass"


def month_payload(year: int, month: int, runs: list[dict] | None = None) -> dict:
    runs = load_runs() if runs is None else runs
    prefix = f"{year:04d}-{month:02d}-"
    grouped: dict[str, list[dict]] = {}
    for run in runs:
        if run["date"].startswith(prefix):
            grouped.setdefault(run["date"], []).append(run)
    days = {
        date: {
            "status": day_status(items),
            "branches": day_branches(items),
            "runs": len(items),
            "failed": sum(item["failed"] for item in items),
        }
        for date, items in grouped.items()
    }
    return {"year": year, "month": month, "today": beijing_today(), "days": days}


def open_issues_payload(runs: list[dict] | None = None) -> dict:
    source = load_runs() if runs is None else runs
    first_seen = issue_first_seen(source)
    issues = []
    sync_errors = []
    for number, seen in sorted(first_seen.items(), key=lambda item: (item[1], item[0])):
        state = issue_state(number)
        if state.get("closed") is None:
            sync_errors.append({"number": number, "error": state.get("error") or "Issue 状态未知"})
            continue
        if state.get("closed") is not False:
            continue
        issues.append(
            {
                "number": state["number"],
                "title": state.get("title") or "",
                "html_url": state["html_url"],
                "assignees": state.get("assignees") or [],
                "introduced": state.get("created_at") or seen,
            }
        )
    return {
        "today": beijing_today(),
        "issues": issues,
        "sync_ok": not sync_errors,
        "sync_errors": sync_errors,
    }


def day_payload(date: str, runs: list[dict] | None = None) -> dict:
    source = load_runs() if runs is None else runs
    first_seen = issue_first_seen(source)
    history = failure_history(source)
    runs = [
        attach_issues(annotate_repeated_failures(run, history), first_seen)
        for run in source
        if run["date"] == date
    ]
    runs.sort(key=lambda run: (run["branch"] != "master", run["label"] != "master", run["started"]))
    return {"date": date, "today": beijing_today(), "runs": runs}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        print(f"{self.address_string()} {fmt % args}")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path == "/":
            page = (ROOT / "index.html").read_bytes()
            self._send(200, page, "text/html; charset=utf-8")
            return
        if parsed.path == "/config.js":
            config = (ROOT / "config.js").read_bytes()
            self._send(200, config, "application/javascript; charset=utf-8")
            return
        if parsed.path == "/api/month":
            today = datetime.now(BEIJING).date()
            year = int(query.get("year", [str(today.year)])[0])
            month = int(query.get("month", [str(today.month)])[0])
            body = json.dumps(month_payload(year, month), ensure_ascii=False).encode()
            self._send(200, body, "application/json; charset=utf-8")
            return
        if parsed.path == "/api/open-issues":
            body = json.dumps(open_issues_payload(), ensure_ascii=False).encode()
            self._send(200, body, "application/json; charset=utf-8")
            return
        if parsed.path.startswith("/logs/"):
            target = log_file(parsed.path.removeprefix("/logs/"))
            if target is None:
                self._send(404, b"not found", "text/plain; charset=utf-8")
                return
            self._send(200, target.read_bytes(), "text/plain; charset=utf-8")
            return
        if parsed.path == "/api/day":
            date = query.get("date", [beijing_today()])[0]
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
                self._send(400, b'{"error":"bad date"}', "application/json")
                return
            body = json.dumps(day_payload(date), ensure_ascii=False).encode()
            self._send(200, body, "application/json; charset=utf-8")
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"nightly board http://{HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
