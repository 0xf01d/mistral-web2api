"""The session has to behave like one visitor, not a new one per request.

The Le Chat web app sends 13 cookies on every /api/chat call. login.py gets us
one (the Ory session); the rest arrive as Set-Cookie on the first response and
rotate from then on. Dropping them makes each request a fresh anonymous
visitor, which is what the gateway was doing.
"""
import importlib
import json
import os
import sys

import pytest

sys.path.insert(0, '/opt/data/work/mistral/web2api')


@pytest.fixture()
def store(tmp_path, monkeypatch):
    """A session store pointed at a throwaway session.json."""
    sess = {
        '_meta': {'email': 'x@example.com'},
        'cookies': {'ory_session_abc': {'value': 'ORY'}},
    }
    p = tmp_path / 'session.json'
    p.write_text(json.dumps(sess))
    from src import session as s
    importlib.reload(s)
    monkeypatch.setattr(s, 'SESSION_PATH', str(p))
    s.reset()
    return s


def test_rotation_is_kept(store):
    assert store.cookie_header() == 'ory_session_abc=ORY'
    store.absorb([
        'anonymousUser=anon-1; Path=/; Expires=Sun, 05 Dec 2027 16:58:40 GMT',
        'csrftoken=CSRF1; Path=/; Secure; SameSite=strict',
        '__cf_bm=bm1; Path=/; HttpOnly',
    ])
    header = store.cookie_header()
    for expected in ('ory_session_abc=ORY', 'anonymousUser=anon-1',
                     'csrftoken=CSRF1', '__cf_bm=bm1'):
        assert expected in header, header
    assert store.csrf() == 'CSRF1'


def test_a_rotated_value_replaces_the_old_one(store):
    store.absorb(['anonymousUser=anon-1; Path=/'])
    store.absorb(['anonymousUser=anon-2; Path=/'])
    header = store.cookie_header()
    assert 'anonymousUser=anon-2' in header
    assert 'anon-1' not in header


def test_the_second_request_carries_the_rotation(store):
    """The whole point: two turns, same anonymousUser.

    Before this, an anonymousUser arrived on every response and was discarded,
    so the server saw a different visitor each time.
    """
    first = store.cookie_header()
    store.absorb(['anonymousUser=anon-1; Path=/'])
    second = store.cookie_header()
    assert first != second
    assert 'anonymousUser=anon-1' in second


def test_an_empty_cookie_is_a_deletion(store):
    store.absorb(['__cf_bm=bm1; Path=/'])
    store.absorb(['__cf_bm=; Max-Age=0; Path=/'])
    assert '__cf_bm' not in store.cookie_header()


def test_a_public_suffix_set_cookie_is_not_mistaken_for_a_name():
    """Cloudflare sends cookie attributes that have no '=' before the first
    ';' — those must not become jar entries."""
    from src import session as s
    importlib.reload(s)
    s._jar = {'ory_session_abc': 'ORY'}
    s.absorb(['.1387482-1.0.1.1-M8s438Gh88iQ; HttpOnly; Domain=mistral.ai'])
    assert all('=' not in n for n in s._jar)
    s.reset()


def test_expired_session_is_refused(tmp_path, monkeypatch):
    from src import session as s
    importlib.reload(s)
    p = tmp_path / 'session.json'
    p.write_text(json.dumps({
        '_meta': {'expires_at': '2020-01-01T00:00:00Z'},
        'cookies': {'ory_session_abc': {'value': 'ORY'}},
    }))
    monkeypatch.setattr(s, 'SESSION_PATH', str(p))
    s.reset()
    with pytest.raises(s.SessionExpired):
        s.cookie_header()
