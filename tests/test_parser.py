"""Replay a captured tRPC stream through the parser.

The fixture is a real HAR from the Le Chat web app, not a hand-written stream:
the shapes that broke the old parser (per-chunk JSON patches, nested
_context/endTime, reasoning chunks, an image chunk with no text) are only
visible in traffic the server actually produced.
"""
import json
import sys

import pytest

sys.path.insert(0, '/opt/data/work/mistral/web2api')
from src import upstream

HAR = '/opt/data/cache/scratch/har.txt'


def replay(text):
    turn = upstream.Turn()
    out = []
    for line in text.split('\n'):
        data, done = upstream.parse_sse_line(line)
        if data is None:
            if done:
                break
            continue
        turn.apply(data.get('patches'))
        d = turn.delta()
        if d:
            out.append(d)
    turn.harvest()
    return ''.join(out), turn.full(), turn.images, turn.tools


@pytest.fixture(scope='module')
def image_turn():
    har = json.load(open(HAR))
    chats = [e for e in har['log']['entries']
             if e['request']['url'].endswith('/api/chat')]
    return replay(chats[1]['response']['content']['text'])


def test_streams_the_whole_answer(image_turn):
    streamed, full, _, _ = image_turn
    assert streamed == full
    assert 'red triangle' in full
    # the old parser kept one fragment ("Simple") and dropped the rest
    assert len(full) > 50


def test_reasoning_is_not_the_answer(image_turn):
    _, full, _, _ = image_turn
    assert not full.startswith('User wants')
    assert 'search_tool_functions' not in full


def test_image_url_is_kept(image_turn):
    _, _, images, _ = image_turn
    assert images, 'image request produced no url'
    assert images[0].startswith('https://')


def test_tool_calls_are_kept(image_turn):
    _, _, _, tools = image_turn
    names = [t['name'] for t in tools]
    assert 'generate_image' in names, names


def test_nested_patch_does_not_clobber_its_parent():
    turn = upstream.Turn()
    turn.apply([{'op': 'add', 'path': '/contentChunks/0',
                 'value': {'type': 'text', 'text': 'hi',
                           '_context': {'type': 'reasoning'}}}])
    turn.apply([{'op': 'replace',
                 'path': '/contentChunks/0/_context/endTime',
                 'value': 123}])
    assert turn.chunks[0]['_context']['type'] == 'reasoning'
    assert turn.full() == ''
