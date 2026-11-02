import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from core.roi_editor import EditorState, make_server


@pytest.fixture
def server(tmp_path):
    state = EditorState(np.full((90, 160, 3), 127, dtype=np.uint8), tmp_path / "rois.json", "test.jpg")
    srv = make_server(state, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", tmp_path / "rois.json"
    srv.shutdown()
    srv.server_close()


ZONE = {"rois": [{"name": "Sofa", "policy": "forbidden", "polygon": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]]}]}


def _status(req):
    try:
        return urllib.request.urlopen(req).status
    except urllib.error.HTTPError as exc:
        return exc.code


def _post(url, headers):
    return urllib.request.Request(url, json.dumps(ZONE).encode(), headers, method="POST")


def test_own_page_requests_pass(server):
    base, out = server
    assert _status(urllib.request.Request(base + "/")) == 200
    origin = {"Content-Type": "application/json", "Origin": base}
    assert _status(_post(base + "/api/rois", origin)) == 200
    assert out.exists()


def test_rebinding_host_is_refused(server):
    base, _ = server
    assert _status(urllib.request.Request(base + "/snapshot.jpg", headers={"Host": "evil.example:80"})) == 403


@pytest.mark.parametrize("headers", [
    {"Content-Type": "text/plain"},                                          # "simple" cross-site form/fetch
    {"Content-Type": "application/json", "Origin": "https://evil.example"},  # foreign page
    {},
])
def test_foreign_posts_are_refused_and_change_nothing(server, headers):
    base, out = server
    assert _status(_post(base + "/api/rois", headers)) == 403
    assert not out.exists()
