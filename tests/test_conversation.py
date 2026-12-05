"""A continuing conversation must continue the upstream chat, not restart it.

The browser sends `mode: create` for a new chat and `mode: append` with the
chatId and a messageId for every turn after that. The gateway used to send
`create` every time and re-serialise the transcript as text, so the model had
no conversation — and the upstream accumulated one abandoned chat per turn.
"""
import sys

import pytest

sys.path.insert(0, '/opt/data/work/mistral/web2api')
from src import upstream


def test_first_turn_creates_a_chat():
    body = upstream.build_body('hello')
    assert body['mode'] == 'create'
    assert body['content'] == [{'type': 'text', 'text': 'hello'}]
    assert 'chatId' not in body


def test_continuing_turn_appends():
    body = upstream.build_body('and then?', chat_id='chat-123')
    assert body['mode'] == 'append'
    assert body['chatId'] == 'chat-123'
    assert body['messageInput'] == [{'type': 'text', 'text': 'and then?'}]
    assert body['messageId'], 'append needs a messageId'


def test_append_does_not_send_create_only_fields():
    """The web app sends a different shape for append: content/files belong to
    create. Sending both is what a hand-rolled body gets wrong."""
    body = upstream.build_body('x', chat_id='chat-123')
    for key in ('content', 'files', 'productType', 'incognito'):
        assert key not in body, key


def test_each_append_gets_a_fresh_message_id():
    a = upstream.build_body('x', chat_id='c1')['messageId']
    b = upstream.build_body('x', chat_id='c1')['messageId']
    assert a != b


def test_the_created_chat_id_is_read_from_the_bootstrap_event():
    data = {'type': 'bootstrap',
            'chat': {'id': 'c05d0567-d142-413f-bde0-28f8b2d56ab6'}}
    assert upstream._chat_id_from(data) == 'c05d0567-d142-413f-bde0-28f8b2d56ab6'
    assert upstream._chat_id_from({'patches': []}) is None


def test_server_plans_append_when_the_conversation_is_known():
    from src import server
    server._CHATS.clear()
    turn1 = [{'role': 'user', 'content': 'remember PLATYPUS'}]
    prompt, chat_id = server._plan(turn1)
    assert chat_id is None, 'a new conversation must create a chat'
    server._remember_chat(turn1, 'chat-9')

    turn2 = turn1 + [{'role': 'assistant', 'content': 'OK'},
                     {'role': 'user', 'content': 'what word?'}]
    prompt, chat_id = server._plan(turn2)
    assert chat_id == 'chat-9'
    assert prompt == 'what word?', 'only the new turn goes upstream on append'
    server._CHATS.clear()


def test_server_falls_back_to_create_when_the_mapping_is_gone():
    from src import server
    server._CHATS.clear()
    turn = [{'role': 'user', 'content': 'a new conversation'}]
    prompt, chat_id = server._plan(turn)
    assert chat_id is None
    assert 'a new conversation' in prompt
