import json
import logging
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

logger = logging.getLogger(__name__)


class GenerationError(RuntimeError):
    """The provider could not return a usable final answer."""


def require_answer(text, details=''):
    if not isinstance(text, str) or not text.strip():
        raise GenerationError(
            'The model returned no final answer. Check reasoning settings and '
            'the output token limit.' + (f' ({details})' if details else '')
        )
    return text.strip()


class LMStudioProvider:
    """Native LM Studio API; no conversation state or tool integrations."""

    def __init__(self, cfg):
        self.cfg = cfg
        base = cfg.base_url.rstrip('/')
        if base.endswith('/api/v1'):
            base = base[:-7]
        elif base.endswith('/v1'):
            base = base[:-3]
        self.url = base + '/api/v1/chat'
        if not cfg.model:
            raise ValueError('Set LLM_MODEL to the exact model ID in .env')

    def generate(self, prompt):
        cfg = self.cfg
        payload = {
            'model': cfg.model,
            'input': prompt,
            'temperature': cfg.temperature,
            'max_output_tokens': cfg.max_new_tokens,
            'stream': False,
            'store': False,
        }
        if cfg.lmstudio_reasoning != 'auto':
            payload['reasoning'] = cfg.lmstudio_reasoning
        headers = {'Content-Type': 'application/json'}
        if cfg.api_key:
            headers['Authorization'] = f'Bearer {cfg.api_key}'
        request = Request(self.url, data=json.dumps(payload).encode('utf-8'),
                          headers=headers, method='POST')
        try:
            with urlopen(request, timeout=120) as response:
                result = json.load(response)
        except HTTPError as exc:
            raise GenerationError(
                f'LM Studio returned HTTP {exc.code}. Check the model, API '
                'version, and reasoning setting (use auto for models that '
                'do not support reasoning control).'
            ) from exc
        except (URLError, TimeoutError, ValueError) as exc:
            raise GenerationError('Could not read the LM Studio response. Check the local server.') from exc
        stats = result.get('stats') or {}
        logger.info(
            'LM Studio model=%s input_tokens=%s output_tokens=%s reasoning_tokens=%s tokens_per_second=%s',
            cfg.model, stats.get('input_tokens'), stats.get('total_output_tokens'),
            stats.get('reasoning_output_tokens'), stats.get('tokens_per_second')
        )
        text = '\n\n'.join(
            item['content'] for item in (result.get('output') or [])
            if item.get('type') == 'message' and isinstance(item.get('content'), str)
            and item['content'].strip()
        )
        answer = require_answer(text, f"output_tokens={stats.get('total_output_tokens')}, reasoning_tokens={stats.get('reasoning_output_tokens')}")
        if isinstance(stats.get('total_output_tokens'), int) and stats['total_output_tokens'] >= cfg.max_new_tokens:
            logger.warning('LM Studio reached the configured output token limit; answer may be truncated.')
        return answer


class CompatibleProvider:
    def __init__(self, cfg):
        from openai import OpenAI
        self.cfg = cfg
        self.client = OpenAI(base_url=cfg.base_url, api_key=cfg.api_key or 'lm-studio', timeout=120, max_retries=0)
        self.model = cfg.model

    def generate(self, prompt):
        if not self.model:
            models = self.client.models.list().data
            if len(models) != 1:
                raise ValueError('Set LLM_MODEL to the exact loaded chat model ID in .env')
            self.model = models[0].id
        result = self.client.chat.completions.create(model=self.model, messages=[{'role':'user','content':prompt}], temperature=self.cfg.temperature, max_tokens=self.cfg.max_new_tokens)
        if not result.choices:
            raise GenerationError('The provider returned no completion choices.')
        choice = result.choices[0]
        logger.info('Compatible API model=%s finish_reason=%s usage=%s',
                    self.model, choice.finish_reason, result.usage)
        answer = require_answer(choice.message.content, f'finish_reason={choice.finish_reason}')
        if choice.finish_reason == 'length':
            logger.warning('The completion reached its token limit; answer may be truncated.')
        return answer

class TransformersProvider:
    def __init__(self, cfg):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        self.cfg, self.torch = cfg, torch
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.hf_model)
        kwargs = {}
        if cfg.four_bit:
            if not torch.cuda.is_available():
                raise ValueError('4-bit Transformers mode requires a supported CUDA setup. Use LM Studio or disable quantization.')
            kwargs.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16), device_map='auto')
        self.model = AutoModelForCausalLM.from_pretrained(cfg.hf_model, **kwargs)
        if not cfg.four_bit and torch.cuda.is_available():
            self.model.to('cuda')
        self.model.eval()

    def generate(self, prompt):
        inputs = self.tokenizer.apply_chat_template([{'role':'user','content':prompt}], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt')
        if inputs['input_ids'].shape[1] + self.cfg.max_new_tokens > self.cfg.context_window:
            raise ValueError('Prompt exceeds configured context window; reduce TOP_K or CHUNK_SIZE')
        inputs = inputs.to(self.model.device)
        kw = {'max_new_tokens':self.cfg.max_new_tokens, 'do_sample':self.cfg.temperature > 0, 'pad_token_id':self.tokenizer.eos_token_id}
        if self.cfg.temperature > 0:
            kw['temperature'] = self.cfg.temperature
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, **kw)
        return self.tokenizer.decode(output[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)

def make_provider(cfg):
    if cfg.provider == 'transformers':
        return TransformersProvider(cfg)
    if cfg.provider == 'lmstudio' and cfg.lmstudio_api == 'native':
        return LMStudioProvider(cfg)
    return CompatibleProvider(cfg)
