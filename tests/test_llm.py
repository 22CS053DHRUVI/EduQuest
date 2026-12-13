import io
import json
from types import SimpleNamespace
import pytest

from eduquest import llm
from eduquest.pipeline import Pipeline


def settings(**kwargs):
    defaults = dict(base_url='http://127.0.0.1:1234/v1', model='qwen/qwen3.5-4b',
                    api_key='', temperature=0.2, max_new_tokens=512,
                    lmstudio_reasoning='off', provider='lmstudio', lmstudio_api='native')
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def mock_response(monkeypatch, output, stats=None):
    captured = {}
    def open_request(request, timeout):
        captured['url'] = request.full_url
        captured['body'] = json.loads(request.data)
        return io.BytesIO(json.dumps({'output': output, 'stats': stats or {}}).encode())
    monkeypatch.setattr(llm, 'urlopen', open_request)
    return captured


def test_native_request(monkeypatch):
    captured = mock_response(monkeypatch, [
        {'type':'reasoning','content':'not the answer'},
        {'type':'message','content':'Biodiversity is variety of life [S1].'},
    ], {'input_tokens':19,'total_output_tokens':67,'reasoning_output_tokens':0})
    answer = llm.make_provider(settings()).generate('grounded prompt')
    assert answer == 'Biodiversity is variety of life [S1].'
    assert captured['url'] == 'http://127.0.0.1:1234/api/v1/chat'
    assert captured['body'] == {'model':'qwen/qwen3.5-4b','input':'grounded prompt',
        'temperature':0.2,'max_output_tokens':512,'stream':False,'store':False,'reasoning':'off'}


def test_auto_reasoning_omits_parameter(monkeypatch):
    captured = mock_response(monkeypatch, [{'type':'message','content':'READY'}])
    assert llm.LMStudioProvider(settings(lmstudio_reasoning='auto')).generate('test') == 'READY'
    assert 'reasoning' not in captured['body']


def test_reasoning_only_is_generation_error(monkeypatch):
    mock_response(monkeypatch, [{'type':'reasoning','content':'not a final answer'}])
    with pytest.raises(llm.GenerationError, match='no final answer'):
        llm.LMStudioProvider(settings()).generate('test')


def test_pipeline_keeps_evidence_on_empty_answer():
    cfg = SimpleNamespace(context_window=4096,max_new_tokens=512)
    retriever = SimpleNamespace(search=lambda *args: [{'page':1,'text':'Evidence','score':0.8}])
    provider = SimpleNamespace(generate=lambda prompt:'  ')
    answer,sources,timings = Pipeline(cfg,retriever,provider).answer('path','question')
    assert answer.startswith('Generation failed:')
    assert 'No valid inline citation' not in answer
    assert sources[0]['id'] == 'S1'
    assert timings['generation'] >= 0
