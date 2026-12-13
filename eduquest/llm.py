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
        return result.choices[0].message.content or ''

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
    return TransformersProvider(cfg) if cfg.provider == 'transformers' else CompatibleProvider(cfg)
