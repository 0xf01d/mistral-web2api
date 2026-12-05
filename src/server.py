"""mistral-web2api：Mistral Le Chat 网页版 -> OpenAI 兼容 API。监听 127.0.0.1:8082。"""
import json
import os
import secrets
import time
import uuid

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import upstream
from .session import SessionExpired
from .upstream import RateLimited

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API_KEY_PATH = os.path.join(BASE_DIR, 'api_key.txt')
MODEL_ID = 'mistral-large-latest'

# Which Le Chat chat an OpenAI conversation is, keyed by its opening message.
# The OpenAI request carries the whole transcript every turn, so the only
# stable identity a stateless client gives us is how the conversation started.
# Bounded: this is a convenience, not a database.
_CHATS = {}
_CHATS_MAX = 512


def _conversation_key(messages):
    for m in messages:
        if m.get('role') == 'user':
            content = m.get('content', '')
            if isinstance(content, list):
                content = ' '.join(p.get('text', '') for p in content
                                   if isinstance(p, dict))
            return str(content)[:400]
    return ''


def _text_of(content):
    if isinstance(content, list):
        return ' '.join(p.get('text', '') for p in content
                        if isinstance(p, dict) and p.get('type') == 'text')
    return str(content or '')


def _plan(messages):
    """What to send upstream: (prompt, chat_id).

    Continuing a known chat means sending only the new user turn as an
    append: the model already has the earlier ones. Anything else sends the
    whole transcript as a new chat, which is also the fallback when the
    mapping was lost (restart, eviction).
    """
    if messages and messages[-1].get('role') == 'user':
        chat_id = _CHATS.get(_conversation_key(messages))
        if chat_id:
            return _text_of(messages[-1].get('content')), chat_id
    return upstream.messages_to_prompt(messages), None


def _chat_for(messages):
    return _CHATS.get(_conversation_key(messages))


def _remember_chat(messages, chat_id):
    if not chat_id:
        return
    key = _conversation_key(messages)
    if not key:
        return
    if len(_CHATS) >= _CHATS_MAX:
        _CHATS.pop(next(iter(_CHATS)))
    _CHATS[key] = chat_id

app = FastAPI(title='mistral-web2api')


def get_api_key():
    # A container filesystem is usually read-only, so the upstream habit of
    # writing api_key.txt next to the source cannot be relied on: an explicit
    # key from the environment wins, then a mounted file, then a generated one
    # (which only works on a writable volume).
    env_key = os.environ.get('WEB2API_API_KEY', '').strip()
    if env_key:
        return env_key
    if not os.path.exists(API_KEY_PATH):
        key = 'sk-' + secrets.token_hex(16)
        try:
            with open(API_KEY_PATH, 'w') as f:
                f.write(key)
            os.chmod(API_KEY_PATH, 0o600)
        except OSError:
            return key
        return key
    with open(API_KEY_PATH) as f:
        return f.read().strip()


def check_auth(authorization: str = ''):
    if not authorization.startswith('Bearer '):
        raise HTTPException(401, 'Missing Bearer token')
    if authorization[7:] != get_api_key():
        raise HTTPException(401, 'Invalid API key')


@app.get('/health')
def health():
    return {'ok': True}


@app.get('/v1/models')
def list_models(authorization: str = Header('')):
    check_auth(authorization)
    return {
        'object': 'list',
        'data': [{
            'id': MODEL_ID,
            'object': 'model',
            'created': int(time.time()),
            'owned_by': 'mistral-web2api',
        }],
    }


def _openai_chunk(cid, model, delta=None, finish=None):
    d = {'id': cid, 'object': 'chat.completion.chunk',
         'created': int(time.time()), 'model': model, 'choices': [{}]}
    if delta is not None:
        d['choices'][0]['delta'] = delta
    if finish is not None:
        d['choices'][0]['finish_reason'] = finish
    return 'data: ' + json.dumps(d, ensure_ascii=False) + '\n\n'


@app.post('/v1/chat/completions')
async def chat_completions(request: Request, authorization: str = Header('')):
    check_auth(authorization)
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, 'Invalid JSON')
    messages = body.get('messages', [])
    if not messages:
        raise HTTPException(400, 'messages 为空')
    stream = bool(body.get('stream', False))
    model = body.get('model', MODEL_ID)
    prompt, chat_id = _plan(messages)
    cid = 'chatcmpl-' + uuid.uuid4().hex[:12]

    if not stream:
        full_text = ''
        try:
            images = []
            async for kind, text in upstream.chat_stream(prompt, model,
                                                         chat_id):
                if kind == 'FULL':
                    full_text = text
                elif kind == 'IMAGE':
                    images.append(text)
                elif kind == 'CHAT_ID':
                    _remember_chat(messages, text)
        except SessionExpired as e:
            raise HTTPException(401, str(e))
        except RateLimited as e:
            raise HTTPException(429, str(e),
                                headers={'Retry-After': str(e.retry_after)})
        except Exception as e:
            raise HTTPException(502, f'上游调用失败: {e}')
        message = {'role': 'assistant', 'content': full_text}
        if images:
            # the web UI answers an image request with an image and no prose:
            # keep the url where a client can find it instead of dropping it
            message['images'] = [{'type': 'image_url',
                                  'image_url': {'url': u}} for u in images]
        return {
            'id': cid, 'object': 'chat.completion',
            'created': int(time.time()), 'model': model,
            'choices': [{
                'index': 0,
                'message': message,
                'finish_reason': 'stop',
            }],
            'usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0},
        }

    async def gen():
        yield _openai_chunk(cid, model, delta={'role': 'assistant'})
        yielded_any = False
        try:
            async for kind, text in upstream.chat_stream(prompt, model,
                                                         chat_id):
                if kind == 'CHAT_ID':
                    _remember_chat(messages, text)
                    continue
                if kind == 'FULL':
                    if not yielded_any and text:
                        yield _openai_chunk(cid, model, delta={'content': text})
                        yielded_any = True
                    break
                if kind == 'IMAGE':
                    yield _openai_chunk(cid, model, delta={'images': [
                        {'type': 'image_url', 'image_url': {'url': text}}]})
                    continue
                yield _openai_chunk(cid, model, delta={'content': text})
                yielded_any = True
        except SessionExpired as e:
            yield _openai_chunk(cid, model, delta={'content': f'\n[会话过期: {e}]'})
        except RateLimited as e:
            yield _openai_chunk(cid, model, delta={'content': f'\n[上游限流: {e}]'})
        except Exception as e:
            yield _openai_chunk(cid, model, delta={'content': f'\n[上游错误: {e}]'})
        yield _openai_chunk(cid, model, finish='stop')
        yield 'data: [DONE]\n\n'

    return StreamingResponse(gen(), media_type='text/event-stream')


def main():
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8082, log_level='info')


if __name__ == '__main__':
    main()
