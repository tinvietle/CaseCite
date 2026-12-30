import http.client
import io

import pytest

from casecite import explain


def test_dropped_connection_is_retried_then_given_up(monkeypatch):
    calls = []

    def urlopen(request, timeout):
        calls.append(1)
        if len(calls) < 3:
            raise http.client.RemoteDisconnected("closed")
        return io.BytesIO(b'{"ok": 1}')

    monkeypatch.setattr(explain.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(explain.time, "sleep", lambda s: None)
    assert explain.send(None) == {"ok": 1} and len(calls) == 3
    calls.clear()
    with pytest.raises(ConnectionError):
        explain.send(None, attempts=2)
