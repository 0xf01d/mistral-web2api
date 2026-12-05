"""Cookie handling for the Le Chat web session.

The login gives us one cookie (the Ory session). Every response then rotates
the rest — `anonymousUser`, `csrftoken`, Cloudflare's `__cf_bm` and
`_cfuvid` — and the web app sends all of them back on the next call. Dropping
them makes every request look like a brand-new anonymous visitor: a new
anonymousUser id each time, so the server has no reason to treat two calls as
the same person.
"""
import json
import os
import threading
from datetime import datetime, timezone

SESSION_PATH = os.path.normpath(os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'data', 'session.json'))


class SessionExpired(Exception):
    pass


_lock = threading.Lock()
_jar = None          # name -> value, starts from session.json, then rotated
_loaded_at = None


def _is_expired(meta):
    exp = meta.get('expires_at')
    if not exp:
        return False
    # '2027-01-15T17:29:38.701444554Z' has a 9-digit fraction, which
    # fromisoformat rejects; truncate only when there is a fraction to cut.
    exp_clean = exp
    if exp.endswith('Z'):
        body = exp[:-1]
        if '.' in body:
            head, frac = body.split('.', 1)
            body = head + '.' + frac[:6]
        exp_clean = body + '+00:00'
    try:
        exp_dt = datetime.fromisoformat(exp_clean)
    except Exception:
        return False          # unparseable: do not block on it
    return exp_dt < datetime.now(timezone.utc)


def _load_jar():
    """Read session.json once and seed the live jar from it."""
    global _jar, _loaded_at
    if _jar is not None:
        return _jar
    if not os.path.exists(SESSION_PATH):
        raise SessionExpired('data/session.json is missing: run login.py first')
    with open(SESSION_PATH) as f:
        sess = json.load(f)
    if _is_expired(sess.get('_meta', {})):
        raise SessionExpired('session expired: re-run login.py')
    cookies = sess.get('cookies', {})
    if not cookies:
        raise SessionExpired('no cookies in session.json: re-run login.py')
    _jar = {n: v['value'] for n, v in cookies.items()}
    _loaded_at = datetime.now(timezone.utc)
    return _jar


def cookie_header():
    """The Cookie header, including everything the server has rotated in."""
    with _lock:
        jar = _load_jar()
        return '; '.join(f'{n}={v}' for n, v in jar.items())


def csrf():
    with _lock:
        jar = _load_jar()
        return jar.get('csrftoken', '')


def absorb(set_cookie_values):
    """Merge Set-Cookie values from a response into the jar.

    Called with every response: the rotation is what keeps the server
    recognising the same visitor. `Expires` in the past means deletion, which
    the web app honours too, so a cookie that arrives empty is dropped.
    """
    if not set_cookie_values:
        return
    with _lock:
        jar = _load_jar()
        for raw in set_cookie_values:
            head = raw.split(';', 1)[0]
            if '=' not in head:
                continue
            name, value = head.split('=', 1)
            name = name.strip()
            value = value.strip()
            if not name:
                continue
            if value == '':
                jar.pop(name, None)
            else:
                jar[name] = value


def reset():
    """Forget the live jar so the next call reloads session.json."""
    global _jar, _loaded_at
    with _lock:
        _jar = None
        _loaded_at = None
