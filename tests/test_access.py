"""Which requests may change what the pack keeps: a browser on this machine, and nobody else unless the operator says so.

The rule itself is checked on headers, and then on the real routes, registered
on a test server the way ComfyUI registers them: every route that writes,
deletes, opens or reads a path from the request answers a request from
elsewhere with 403 and does none of its work.
"""

from __future__ import annotations

import asyncio
import json
import sys
import types

import pytest

from ace_music_flash import access, model_list, routes

LOCAL = {"Host": "127.0.0.1:8188", "Origin": "http://127.0.0.1:8188", "Sec-Fetch-Site": "same-origin"}
KEY = "ab" * 32


@pytest.fixture(autouse=True)
def switch_off(monkeypatch):
    monkeypatch.delenv(access.SWITCH, raising=False)


@pytest.mark.parametrize("remote, headers", [
    ("127.0.0.1", LOCAL),
    ("::1", {"Host": "[::1]:8188", "Origin": "http://[::1]:8188"}),
    ("::ffff:127.0.0.1", {"Host": "localhost:8188"}),
    ("127.0.0.1", {"host": "LOCALHOST"}),
    ("127.0.0.1", {"Host": "127.0.0.1:8188", "Sec-Fetch-Site": "none"}),
    ("127.0.0.1", {"Host": "127.0.0.1:9000", "Origin": "http://127.0.0.1:9000", "Sec-Fetch-Site": "same-origin"}),
])
def test_a_browser_on_this_machine_may(remote, headers):
    """The last case is an SSH tunnel from another computer on a port of its own: sshd connects from the server."""
    assert access.refusal(remote, headers) == ""


@pytest.mark.parametrize("remote, headers", [
    ("192.168.1.20", LOCAL),
    ("127.0.0.1", dict(LOCAL, Host="comfy.example:8188")),
    ("127.0.0.1", dict(LOCAL, Host="192.168.1.10:8188")),
    ("127.0.0.1", {"Host": "127.0.0.1:8188"} | {"X-Forwarded-For": "203.0.113.9"}),
    ("127.0.0.1", {"Host": "127.0.0.1:8188", "Forwarded": "for=203.0.113.9"}),
    ("127.0.0.1", {"Host": "127.0.0.1:8188", "X-Real-IP": "203.0.113.9"}),
    ("127.0.0.1", dict(LOCAL, **{"Sec-Fetch-Site": "cross-site"})),
    ("127.0.0.1", dict(LOCAL, **{"Sec-Fetch-Site": "same-site"})),
    ("127.0.0.1", dict(LOCAL, Origin="http://evil.example")),
    ("127.0.0.1", dict(LOCAL, Origin="null")),
    ("127.0.0.1", {}),
    (None, LOCAL),
])
def test_anyone_else_is_refused_and_told_how_to_allow_it(remote, headers):
    """Another address, a host that is not this machine, a proxy, another site's page."""
    said = access.refusal(remote, headers)
    assert said == access.REMOTE and access.SWITCH in said and "ssh -L" in said


def test_the_operator_can_open_them_to_the_network():
    assert access.refusal("192.168.1.20", {"Host": "comfy.example"}, {access.SWITCH: "1"}) == ""
    assert access.refusal("192.168.1.20", {"Host": "comfy.example"}, {access.SWITCH: "0"}) == access.REMOTE


def test_an_aiohttp_request_is_read_by_its_peer_and_headers():
    request = types.SimpleNamespace(remote="127.0.0.1", headers={"Host": "127.0.0.1:8188"})
    assert access.refusal_of(request) == ""
    request.remote = "10.0.0.7"
    assert access.refusal_of(request) == access.REMOTE


GUARDED = [
    ("/ace-flash/midi/tracks", {"name": "unknown.mid"}),
    ("/ace-flash/writers/import", {"writers": []}),
    ("/ace-flash/writers/save", {"entry": {"name": "N", "repo": "o/n", "file": "n.gguf"}}),
    ("/ace-flash/writers/delete", {"name": "N"}),
    ("/ace-flash/writers/restore", {}),
    ("/ace-flash/writers/check", {"entry": {"name": "N", "file": "C:\\Windows\\win.ini.gguf"}}),
    ("/ace-flash/writers/open", {"what": "folder"}),
]


@pytest.fixture
def server(monkeypatch):
    """The pack's routes registered on a test server; ``done`` names the work each one reached."""
    pytest.importorskip("aiohttp")
    from aiohttp import web

    table = web.RouteTableDef()
    fake = types.ModuleType("server")
    fake.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(routes=table))
    monkeypatch.setitem(sys.modules, "server", fake)
    done = []

    def did(what, answer=None):
        def work(*args, **kwargs):
            done.append((what, args, kwargs))
            return dict(answer or {"ok": True})
        return work

    from ace_music_flash import load_midi

    monkeypatch.setattr(load_midi, "summary", did("tracks"))
    monkeypatch.setattr(model_list, "save", did("save"))
    monkeypatch.setattr(model_list, "delete", did("delete"))
    monkeypatch.setattr(model_list, "restore", did("restore"))
    monkeypatch.setattr(model_list, "check", did("check"))
    monkeypatch.setattr(model_list, "reveal", did("open"))
    monkeypatch.setattr(model_list, "listing", did("listing"))
    routes.register()

    def run(calls):
        from aiohttp.test_utils import TestClient, TestServer

        async def main():
            app = web.Application()
            app.add_routes(table)
            async with TestClient(TestServer(app)) as client:
                return await calls(client)

        return asyncio.run(main())

    return run, done


def test_every_route_that_changes_something_refuses_a_request_from_elsewhere(server):
    run, done = server

    async def calls(client):
        found = []
        for path, body in GUARDED:
            answer = await client.post(path, json=body, headers={"Host": "comfy.example:8188"})
            found.append((path, answer.status, json.loads(await answer.text())))
        return found

    for path, status, payload in run(calls):
        assert status == 403, path
        assert payload == {"ok": False, "error": access.REMOTE, "local": False}, path
    assert done == [], "none of them did any of its work"


def test_the_same_routes_answer_a_browser_on_this_machine(server):
    run, done = server

    async def calls(client):
        return [(await client.post(path, json=body)).status for path, body in GUARDED]

    assert run(calls) == [200] * len(GUARDED)
    assert [what for what, _args, _kwargs in done] == ["tracks", "save", "delete", "restore", "check", "open"]


def test_the_lists_say_whether_the_browser_may_change_them(server):
    run, done = server

    async def calls(client):
        far = {"Host": "comfy.example:8188"}
        writers_far = json.loads(await (await client.get("/ace-flash/writers", headers=far)).text())
        writers_here = json.loads(await (await client.get("/ace-flash/writers")).text())
        return writers_far, writers_here

    writers_far, writers_here = run(calls)
    assert [args for what, args, _kwargs in done if what == "listing"] == [(False,), (True,)]
    assert writers_far["local"] is False and writers_far["refused"] == access.REMOTE
    assert writers_here["local"] is True and writers_here["refused"] == ""


def test_song_routes_and_playback_are_local(server, tmp_path, monkeypatch):
    from ace_music_flash import paths, songs

    monkeypatch.setattr(paths, "user_dir", lambda: str(tmp_path))
    run, _ = server

    async def calls(client):
        headers = {"Host": "comfy.example:8188"}
        assert (await client.post("/ace-flash/stream", json={}, headers=headers)).status == 403
        assert (await client.post("/ace-flash/stream", json={"token": "unknown"})).status == 400
        for action in ("list", "open", "note", "delete", "clear", "usage"):
            response = await client.post("/ace-flash/songs", json={"action": action}, headers=headers)
            assert response.status == 403
        for path in ("/ace-flash/sound", "/ace-flash/sound/selection"):
            assert (await client.get(path, headers=headers)).status == 403
        assert not list(tmp_path.iterdir())
        response = await client.post("/ace-flash/songs", json={"action": "open", "id": "../song"})
        assert response.status == 400
        response = await client.post("/ace-flash/songs", json={"action": "usage"})
        assert await response.json() == {"ok": True, "limit": songs.DISK_BYTES, "cache": 0}
        monkeypatch.setattr(songs, "read", lambda key, audio: {
            "id": key, "info": {"lyrics": "A song", "private": "omit"}, "bars": [[0, "verse", 0, 1]]})
        response = await client.post("/ace-flash/songs", json={"action": "open", "id": "test"})
        assert (await response.json())["song"] == {
            "id": "test", "lyrics": "A song", "local_edit": False, "caption": "", "bars": [[0, "verse", 0, 1]]}
        monkeypatch.setattr(songs, "sound", lambda *args: b"0123456789")
        for value, expected in (("2-4", b"234"), ("8-", b"89"), ("-3", b"789")):
            response = await client.get("/ace-flash/sound?id=test", headers={"Range": "bytes=" + value})
            assert response.status == 206 and await response.read() == expected
        response = await client.get("/ace-flash/sound?id=test", headers={"Range": "bytes=10-"})
        assert response.status == 416

    run(calls)
