from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env')

def flag(name, default=False):
    return os.getenv(name, str(default)).lower() in ('1', 'true', 'yes')

def path(name, default):
    return (ROOT / os.getenv(name, default)).resolve()

@dataclass(frozen=True)
class Settings:
    provider: str = os.getenv('LLM_PROVIDER', 'lmstudio')
    base_url: str = os.getenv('LLM_BASE_URL', 'http://127.0.0.1:1234/v1')
    model: str = os.getenv('LLM_MODEL', '')
    api_key: str = os.getenv('LLM_API_KEY', '')
    lmstudio_api: str = os.getenv('LMSTUDIO_API', 'native').lower()
    lmstudio_reasoning: str = os.getenv('LMSTUDIO_REASONING', 'off').lower()
    hf_model: str = os.getenv('HF_MODEL', 'mistralai/Mistral-7B-Instruct-v0.1')
    four_bit: bool = flag('HF_LOAD_IN_4BIT', True)
    embedding_model: str = os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-mpnet-base-v2')
    embedding_device: str = os.getenv('EMBEDDING_DEVICE', 'cpu')
    chunk_size: int = int(os.getenv('CHUNK_SIZE', '300'))
    overlap: int = int(os.getenv('CHUNK_OVERLAP', '50'))
    top_k: int = int(os.getenv('TOP_K', '5'))
    min_similarity: float = float(os.getenv('MIN_SIMILARITY', '0.25'))
    context_window: int = int(os.getenv('CONTEXT_WINDOW', '4096'))
    max_new_tokens: int = int(os.getenv('MAX_NEW_TOKENS', '400'))
    temperature: float = float(os.getenv('TEMPERATURE', '0.2'))
    data_dir: Path = path('DATA_DIR', 'data/ncert')
    index_dir: Path = path('INDEX_DIR', 'storage/indexes')
    host: str = os.getenv('APP_HOST', '127.0.0.1')
    port: int = int(os.getenv('APP_PORT', '7860'))
    mode: str = os.getenv('APP_MODE', 'local')
    uploads: bool = flag('ALLOW_UPLOADS', True)
    remote_documents: bool = flag('ALLOW_REMOTE_DOCUMENTS', False)

    def validate(self):
        if self.provider not in {'lmstudio', 'openai_compatible', 'transformers'}:
            raise ValueError('Unknown LLM_PROVIDER')
        if self.lmstudio_api not in {'native', 'compatible'}:
            raise ValueError('LMSTUDIO_API must be native or compatible')
        if self.lmstudio_reasoning not in {'auto', 'off', 'on', 'low', 'medium', 'high'}:
            raise ValueError('Invalid LMSTUDIO_REASONING')
        if self.max_new_tokens < 1:
            raise ValueError('MAX_NEW_TOKENS must be positive')
        if not 0 <= self.overlap < self.chunk_size or self.top_k < 1:
            raise ValueError('Invalid chunk or retrieval settings')
        if self.context_window <= self.max_new_tokens + 512:
            raise ValueError('Context window is too small')
        if not -1 <= self.min_similarity <= 1 or not 0 <= self.temperature <= 1:
            raise ValueError('Invalid generation/retrieval settings')
        if self.mode not in {'local','demo'}:
            raise ValueError('Invalid APP_MODE')
        if self.provider == 'openai_compatible' and not all((self.model, self.api_key, self.base_url.startswith('https://'))):
            raise ValueError('Hosted provider requires HTTPS, model and API key')
        if self.mode == 'local' and self.host not in {'127.0.0.1', 'localhost', '::1'}:
            raise ValueError('Local mode must bind to loopback')
        return self
