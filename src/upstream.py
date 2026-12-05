"""Mistral Le Chat web client: call /api/chat, parse the tRPC patch stream.

The stream does not send text: it sends JSON-patch operations against a
document ({"op":"add","path":"/contentChunks/3","value":{...}},
{"op":"append","path":"/contentChunks/3/text","value":"Hel"}). A parser that
only understands "replace /contentChunks" keeps one fragment of the answer and
drops the rest, so the reply comes back truncated.
"""
import json
import os
import random
import string
import uuid
from datetime import datetime

import httpx

from . import session as session_store

CHAT_URL = 'https://chat.mistral.ai/api/chat'
UPSTREAM_MODEL = 'mistral-large-latest'


def _rand_id(n=8):
    return ''.join(random.choices(string.ascii_lowercase + string.digits, k=n))


# What the web app sends. With an empty list the server answers as a plain
# chatbot: no image generation, no search, no code interpreter, no tools.
FEATURES = [
    'beta-code-interpreter',
    'beta-imagegen',
    'beta-trampoline',
    'beta-websearch',
    'agentic-harness',
]


def build_body(prompt_text, model=UPSTREAM_MODEL, chat_id=None):
    """The first turn creates a chat; later turns append to it.

    The web app sends `mode: append` with the chatId and a fresh messageId
    when the conversation continues, and the model sees its own earlier turns
    instead of a re-serialised transcript.
    """
    today = datetime.now().strftime('%Y-%m-%d')
    body = {
        'content': [{'type': 'text', 'text': prompt_text}],
        'mode': 'append' if chat_id else 'create',
        'productType': 'work',  # "chat" is gone upstream
        'modelConfig': {'model_alias': model, 'reasoning_effort': 'high'},
        'stableAnonymousIdentifier': _rand_id(6),
        'features': FEATURES,
        'incognito': False,
        'files': [],
        'clientPromptData': {
            'currentDate': today,
            'userTimezone': 'T+01:00 (Europe/Amsterdam)',
        },
        'disabledFeatures': [],
    }
    if chat_id:
        # appending needs the same body under different keys: the browser
        # sends messageInput/messageFiles/messageId, not content/files
        body.pop('content')
        body.pop('files')
        body.pop('productType')
        body.pop('incognito')
        body['chatId'] = chat_id
        body['messageInput'] = [{'type': 'text', 'text': prompt_text}]
        body['messageFiles'] = []
        body['messageId'] = str(uuid.uuid4())
        body['preventFeaturesAndIntegrationsPersistence'] = False
    return body


def messages_to_prompt(messages):
    """OpenAI messages -> one prompt string (system first, roles labelled)."""
    parts = []
    for m in messages:
        role = m.get('role', 'user')
        content = m.get('content', '')
        if isinstance(content, list):
            content = ' '.join(
                p.get('text', '') for p in content if p.get('type') == 'text')
        if role == 'system':
            parts.append(f'[System]\n{content}')
        elif role == 'assistant':
            parts.append(f'Assistant: {content}')
        else:
            parts.append(f'User: {content}')
    return '\n\n'.join(parts)


class RateLimited(Exception):
    def __init__(self, retry_after):
        self.retry_after = retry_after
        super().__init__(f'upstream rate limited, wait ~{retry_after // 60} min')


class Turn:
    """The document the patches are applied to, plus what is worth emitting."""

    def __init__(self):
        self.chunks = {}          # index -> chunk dict
        self.emitted = ''         # text already handed to the client
        self.images = []
        self.tools = []

    # -- patch application -------------------------------------------------
    def apply(self, patches):
        for p in patches or []:
            if not isinstance(p, dict):
                continue
            op = p.get('op')
            path = p.get('path') or ''
            val = p.get('value')
            parts = [x for x in path.split('/') if x]
            if not parts or parts[0] != 'contentChunks':
                continue
            if len(parts) == 1:
                if isinstance(val, list):
                    self.chunks = {i: c for i, c in enumerate(val)
                                   if isinstance(c, dict)}
                continue
            try:
                idx = int(parts[1])
            except ValueError:
                continue
            if len(parts) == 2:
                if op == 'add' and isinstance(val, dict):
                    self.chunks[idx] = val
                elif op == 'remove':
                    self.chunks.pop(idx, None)
                elif op == 'replace' and isinstance(val, dict):
                    self.chunks[idx] = val
                continue
            self._patch_nested(self.chunks.setdefault(idx, {}),
                               parts[2:], op, val)

    def _patch_nested(self, node, parts, op, val):
        """Apply one patch at an arbitrary depth.

        Paths like /contentChunks/0/_context/endTime carry a value that must
        land *inside* _context: writing it at the _context key itself replaces
        the object with an integer and loses the field the parser reads.
        """
        key = parts[0]
        if len(parts) == 1:
            if op == 'append' and isinstance(val, str):
                node[key] = node.get(key, '') + val
            elif op in ('add', 'replace'):
                node[key] = val
            elif op == 'remove':
                node.pop(key, None)
            return
        child = node.get(key)
        if not isinstance(child, dict):
            if op == 'remove':
                return
            child = {}
            node[key] = child
        self._patch_nested(child, parts[1:], op, val)

    # -- what came out -----------------------------------------------------
    @staticmethod
    def _reasoning(chunk):
        ctx = chunk.get('_context')
        return isinstance(ctx, dict) and ctx.get('type') == 'reasoning'

    def text(self):
        """The answer only: reasoning chunks are the model thinking aloud."""
        return ''.join(str(self.chunks[i].get('text') or '')
                       for i in sorted(self.chunks)
                       if isinstance(self.chunks[i], dict)
                       and not self._reasoning(self.chunks[i]))

    def harvest(self):
        """Collect images and tool calls once, as they appear."""
        for i in sorted(self.chunks):
            c = self.chunks[i]
            if not isinstance(c, dict) or self._reasoning(c):
                continue
            if c.get('type') == 'image_url':
                url = c.get('imageUrl')
                if url and url not in self.images:
                    self.images.append(url)
            elif c.get('type') in ('tool_call', 'mcp'):
                name = c.get('name')
                if name and name not in [t.get('name') for t in self.tools]:
                    self.tools.append({'name': name,
                                       'type': c.get('type'),
                                       'arguments': c.get('publicArguments')})

    def delta(self):
        """New text since the last call. Assumes text only grows."""
        full = self.text()
        if full.startswith(self.emitted):
            out = full[len(self.emitted):]
        else:
            out = ''            # the document was rewritten; non-stream gets it at the end
        self.emitted = full
        return out

    def full(self):
        return self.text()


def parse_sse_line(line):
    """One "<n>:<json>" line -> (payload dict or None, done bool)."""
    line = line.strip()
    if not line or ':' not in line:
        return None, False
    try:
        payload = json.loads(line.split(':', 1)[1])
    except Exception:
        return None, False
    if payload is None:
        return None, True          # "8:null"
    if isinstance(payload, dict) and payload.get('category') == 'rate_limit':
        raise RateLimited(payload.get('retryAfterSeconds', 0))
    data = payload.get('json')
    if not isinstance(data, dict):
        return None, False
    return data, False


def _chat_id_from(data):
    """The bootstrap event carries the id of the chat just created."""
    chat = data.get('chat')
    if isinstance(chat, dict) and chat.get('id'):
        return chat['id']
    return None


async def chat_stream(prompt_text, model=UPSTREAM_MODEL, chat_id=None):
    """Async generator of ('TEXT', str) / ('IMAGE', url) / ('TOOLS', list).

    Always ends with exactly one ('FULL', text) carrying the whole answer, so
    callers that do not stream do not need their own assembly.
    """
    headers = {
        'Content-Type': 'application/json',
        'Cookie': session_store.cookie_header(),
        'Origin': 'https://chat.mistral.ai',
        'Referer': 'https://chat.mistral.ai/chat',
        'User-Agent': ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                       'AppleWebKit/537.36 (KHTML, like Gecko) '
                       'Chrome/120.0 Safari/537.36'),
    }
    csrf = session_store.csrf()
    if csrf:
        headers['X-CSRFTOKEN'] = csrf
    proxy = (os.environ.get('https_proxy')
             or os.environ.get('HTTPS_PROXY'))
    turn = Turn()
    seen_images = 0
    got_chat_id = None
    async with httpx.AsyncClient(proxy=proxy, timeout=180) as client:
        async with client.stream('POST', CHAT_URL,
                                 json=build_body(prompt_text, model, chat_id),
                                 headers=headers) as resp:
            # Absorb before anything else: the rotation headers are what make
            # the next request look like the same visitor.
            session_store.absorb(resp.headers.get_list('set-cookie'))
            if resp.status_code == 401:
                raise RuntimeError('upstream 401: the web session expired')
            resp.raise_for_status()
            buf = ''
            done = False
            async for piece in resp.aiter_text():
                buf += piece
                while '\n' in buf:
                    line, buf = buf.split('\n', 1)
                    data, done = parse_sse_line(line)
                    if data is None:
                        continue
                    new_id = _chat_id_from(data)
                    if new_id and not got_chat_id:
                        got_chat_id = new_id
                    turn.apply(data.get('patches'))
                    out = turn.delta()
                    if out:
                        yield ('TEXT', out)
                    turn.harvest()
                    while seen_images < len(turn.images):
                        yield ('IMAGE', turn.images[seen_images])
                        seen_images += 1
                if done:
                    break
            if buf.strip():
                data, _ = parse_sse_line(buf)
                if data is not None:
                    turn.apply(data.get('patches'))
                    out = turn.delta()
                    if out:
                        yield ('TEXT', out)
                    turn.harvest()
    if turn.tools:
        yield ('TOOLS', turn.tools)
    yield ('CHAT_ID', got_chat_id or chat_id or '')
    yield ('FULL', turn.full())
