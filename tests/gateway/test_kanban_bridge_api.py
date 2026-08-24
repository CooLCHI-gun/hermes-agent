"""Integration tests for the kanban API bridge (/api/kanban/*).

Exercises the full Hermex-facing contract through a standalone aiohttp
server that mirrors gateway/platforms/api_server.py wiring (Bearer auth,
JSON body handling, /p/<profile> mirror, match_info canonicalization)
against ``hermes_cli.kanban_api_bridge`` with an isolated HERMES_HOME.

Run: pytest tests/gateway/test_kanban_bridge_api.py
"""

from __future__ import annotations

import asyncio
import json
import os

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from hermes_cli.kanban_api_bridge import handle_kanban_request

API_KEY = "test-key"


async def _kanban_handler(request: web.Request) -> web.Response:
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer ") or auth[7:].strip() != API_KEY:
        return web.json_response({"error": "unauthorized"}, status=401)
    body = None
    if request.method in ("POST", "PATCH", "DELETE"):
        try:
            if request.can_read_body:
                raw = await request.read()
                if raw and raw.strip():
                    body = json.loads(raw)
        except Exception:
            return web.json_response({"error": "invalid JSON body"}, status=400)
    tail = request.match_info.get("tail") or ""
    canonical_path = f"/api/kanban/{tail}" if tail else "/api/kanban"
    status, payload = await asyncio.to_thread(
        handle_kanban_request, request.method, canonical_path, request.query_string, body
    )
    return web.json_response(payload, status=status)


@pytest.mark.asyncio
async def test_kanban_bridge_contract(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    # Import lazily so kanban_db resolves the temp home at call time.
    import importlib

    from hermes_cli import kanban_db

    importlib.reload(kanban_db)

    app = web.Application()
    for method in ("GET", "POST", "PATCH", "DELETE"):
        app.router.add_route(method, "/api/kanban/{tail:.*}", _kanban_handler)
        app.router.add_route(
            method, "/p/{profile}/api/kanban/{tail:.*}", _kanban_handler
        )

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    auth = {"Authorization": f"Bearer {API_KEY}"}
    failures: list[str] = []

    def check(name: str, cond: bool, detail: str = ""):
        if not cond:
            failures.append(f"{name}: {detail}")

    async with ClientSession() as s:
        async def call(method, path, body=None, headers=None, expect=None):
            h = dict(auth)
            if headers:
                h.update(headers)
            resp = await s.request(method, base + path, json=body, headers=h)
            try:
                data = await resp.json()
            except Exception:
                data = None
            if expect is not None:
                check(f"{method} {path}", resp.status == expect,
                      f"expected {expect}, got {resp.status}: {json.dumps(data)[:160] if data else ''}")
            return resp.status, data

        # Auth enforcement
        resp = await s.get(base + "/api/kanban/config")
        check("unauth config -> 401", resp.status == 401, f"got {resp.status}")

        # Config
        _, cfg = await call("GET", "/api/kanban/config", expect=200)
        check("config.columns", isinstance(cfg.get("columns"), list) and len(cfg["columns"]) == 6,
              f"columns={cfg.get('columns')}")
        check("config.read_only false", cfg.get("read_only") is False)

        # Boards
        _, boards = await call("GET", "/api/kanban/boards", expect=200)
        slugs = [b.get("slug") for b in boards.get("boards") or []]
        check("boards has default", "default" in slugs, f"slugs={slugs}")
        check("boards.current present", bool(boards.get("current")), f"current={boards.get('current')}")

        # Board snapshot — Hermex handshake requires changed:true + 6 columns
        _, snap = await call("GET", "/api/kanban/board?board=default", expect=200)
        check("board.changed true", snap.get("changed") is True, f"changed={snap.get('changed')}")
        names = [c.get("name") for c in snap.get("columns") or []]
        check("board columns", names == ["triage", "todo", "ready", "running", "blocked", "done"],
              f"names={names}")

        # Create card (Hermex create-card body shape)
        _, created = await call("POST", "/api/kanban/tasks?board=default", body={
            "title": "Test card",
            "body": "Body text",
            "status": "todo",
            "priority": 3,
            "assignee": "default",
            "tenant": "test",
            "workspace_kind": "scratch",
            "workspace_path": "/tmp",
            "skills": ["python"],
            "max_runtime_seconds": 600,
            "idempotency_key": "itest-1",
        }, expect=200)
        task = created.get("task") or {}
        card_id = task.get("id")
        check("create task id", bool(card_id), f"task={json.dumps(task)[:160]}")
        check("create task status", task.get("status") == "todo", f"status={task.get('status')}")

        _, created2 = await call("POST", "/api/kanban/tasks?board=default", body={
            "title": "Dependent", "status": "todo", "idempotency_key": "itest-2"
        }, expect=200)
        card2_id = (created2.get("task") or {}).get("id")
        check("create second card", bool(card2_id), f"task2={created2}")

        # Card detail
        _, detail = await call("GET", f"/api/kanban/tasks/{card_id}?board=default", expect=200)
        check("detail id", (detail.get("task") or {}).get("id") == card_id, f"detail={json.dumps(detail)[:160]}")
        check("detail sections", all(k in detail for k in ("comments", "events", "links", "runs")),
              f"keys={list(detail.keys())}")

        # Status transitions
        _, patched = await call("PATCH", f"/api/kanban/tasks/{card_id}?board=default",
                                body={"status": "ready"}, expect=200)
        check("patch to ready", (patched.get("task") or {}).get("status") == "ready",
              f"status={(patched.get('task') or {}).get('status')}")
        _, blocked = await call("POST", f"/api/kanban/tasks/{card_id}/block?board=default",
                                body={"reason": "test"}, expect=200)
        check("block", (blocked.get("task") or {}).get("status") == "blocked",
              f"status={(blocked.get('task') or {}).get('status')}")
        _, unblocked = await call("POST", f"/api/kanban/tasks/{card_id}/unblock?board=default",
                                  body={}, expect=200)
        check("unblock", (unblocked.get("task") or {}).get("status") == "ready",
              f"status={(unblocked.get('task') or {}).get('status')}")
        # Raw 'running' writes are owned by the dispatcher/claim path
        await call("PATCH", f"/api/kanban/tasks/{card_id}?board=default",
                   body={"status": "running"}, expect=400)

        # Comment
        _, comment = await call("POST", f"/api/kanban/tasks/{card_id}/comments?board=default",
                                body={"body": "hello"}, expect=200)
        check("comment ok", comment.get("ok") is True and bool(comment.get("comment_id")),
              f"comment={comment}")

        # Dependency links
        _, link = await call("POST", "/api/kanban/links?board=default",
                             body={"parent_id": card_id, "child_id": card2_id}, expect=200)
        check("link ok", link.get("ok") is True, f"link={link}")
        _, detail2 = await call("GET", f"/api/kanban/tasks/{card_id}?board=default", expect=200)
        links = detail2.get("links") or {}
        check("link children", card2_id in (links.get("children") or []), f"links={links}")
        _, unlink = await call("POST", "/api/kanban/links/delete?board=default",
                               body={"parent_id": card_id, "child_id": card2_id}, expect=200)
        check("unlink changed", unlink.get("changed") is True, f"unlink={unlink}")

        # Events / stats / assignees
        _, events = await call("GET", "/api/kanban/events?board=default&since=0", expect=200)
        check("events non-empty", len(events.get("events") or []) > 0, f"n={len(events.get('events') or [])}")
        _, stats = await call("GET", "/api/kanban/stats?board=default", expect=200)
        check("stats ready", (stats.get("by_status") or {}).get("ready", 0) >= 1, f"stats={stats}")
        _, assignees = await call("GET", "/api/kanban/assignees?board=default", expect=200)
        names_ = [a if isinstance(a, str) else (a.get("name") if isinstance(a, dict) else None)
                  for a in (assignees.get("assignees") or [])]
        check("assignees default", "default" in names_, f"assignees={assignees}")

        # Dispatcher dry run — must not spawn anything
        _, dispatch = await call("POST", "/api/kanban/dispatch?board=default&dry_run=true&max=8",
                                 body={}, expect=200)
        check("dispatch dry_run", isinstance(dispatch, dict) and dispatch != {},
              f"dispatch={json.dumps(dispatch)[:160]}")

        # Hermex-compat camelCase aliases on the snapshot card
        _, snap2 = await call("GET", "/api/kanban/board?board=default", expect=200)
        card = None
        for col in snap2.get("columns") or []:
            for c in col.get("tasks") or []:
                if c.get("id") == card_id:
                    card = c
        check("snapshot card found", card is not None, f"snap={json.dumps(snap2)[:200]}")
        if card:
            check("camel commentCount", card.get("commentCount") == 1,
                  f"commentCount={card.get('commentCount')} comment_count={card.get('comment_count')}")
            check("camel linkCounts", isinstance(card.get("linkCounts"), dict),
                  f"linkCounts={card.get('linkCounts')}")
            check("ageSeconds present", card.get("ageSeconds") is not None,
                  f"ageSeconds={card.get('ageSeconds')}")

        # Error mapping
        await call("GET", "/api/kanban/tasks/does-not-exist?board=default", expect=404)
        await call("GET", "/api/kanban/board?board=ghost-board", expect=404)
        await call("GET", "/api/kanban/nope", expect=404)

        # Review-fix edge cases: empty write body -> 400 (not 500), trailing
        # slash tolerated, wrong verb on a real path -> 404.
        resp = await s.post(base + "/api/kanban/tasks?board=default", data=b"",
                            headers=auth)
        check("empty body POST -> 400", resp.status == 400, f"got {resp.status}")
        resp = await s.patch(base + f"/api/kanban/tasks/{card_id}?board=default",
                             data=b"", headers=auth)
        check("empty body PATCH -> 200 no-op", resp.status == 200, f"got {resp.status}")
        await call("GET", "/api/kanban/board/?board=default", expect=200)
        await call("PATCH", "/api/kanban/boards", body={"slug": "x"}, expect=404)

        # /p/<profile> mirror route
        resp = await s.get(base + "/p/default/api/kanban/config", headers=auth)
        check("profile mirror config", resp.status == 200, f"got {resp.status}")

    await runner.cleanup()

    assert not failures, "\n".join(failures)


@pytest.mark.asyncio
async def test_kanban_bridge_real_adapter_e2e(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Exercise the REAL APIServerAdapter._handle_kanban through the actual
    _http_route_table (auth, body parsing, canonical-path rebuild, and the
    /p/<profile> mirror registration exactly as connect() does)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": "sk-test123"}))
    app = web.Application()
    for method, path, handler in adapter._http_route_table():
        if path.startswith("/api/kanban"):
            app.router.add_route(method, path, handler)
            app.router.add_route(method, f"/p/{{profile}}{path}", handler)

    auth = {"Authorization": "Bearer sk-test123"}
    async with TestClient(TestServer(app)) as cli:
        # Unauthenticated -> 401
        resp = await cli.get("/api/kanban/config")
        assert resp.status == 401, f"expected 401, got {resp.status}"

        # Handshake contract through the real handler
        resp = await cli.get("/api/kanban/config", headers=auth)
        assert resp.status == 200
        data = await resp.json()
        assert data.get("columns") == ["triage", "todo", "ready", "running", "blocked", "done"]

        resp = await cli.get("/api/kanban/board?board=default", headers=auth)
        assert resp.status == 200
        data = await resp.json()
        assert data.get("changed") is True
        assert len(data.get("columns") or []) == 6

        # Write path through the real handler
        resp = await cli.post(
            "/api/kanban/tasks?board=default",
            json={"title": "e2e card", "status": "todo", "idempotency_key": "e2e-1"},
            headers=auth,
        )
        assert resp.status == 200, f"got {resp.status}"
        task = (await resp.json()).get("task") or {}
        assert task.get("id") and task.get("status") == "todo"

        # Empty write body must be a clean 400 through the real handler
        resp = await cli.post("/api/kanban/tasks?board=default", data=b"", headers=auth)
        assert resp.status == 400, f"expected 400, got {resp.status}"

        # /p/<profile> mirror via the real registration
        resp = await cli.get("/p/default/api/kanban/config", headers=auth)
        assert resp.status == 200, f"expected 200, got {resp.status}"
