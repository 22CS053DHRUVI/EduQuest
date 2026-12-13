# EduQuest 2.0

**Learn smarter. Understand deeper.**

A configurable NCERT textbook question-answering assistant using traditional Retrieval-Augmented Generation (RAG), with local and hosted LLM support.

Original academic project: [EduQuest](https://github.com/Dhruvimahale08/Retrival-Augmented-Generation) by Dhruvi Mahale, Shruti Panchal and Dhruvi Patel. This is an independent modernization, not an agentic system.

## Architecture

```mermaid
flowchart TD
    A[NCERT PDF] --> B[PyMuPDF text extraction]
    B --> C[LangChain token-aware chunking]
    C --> D[MPNet embeddings]
    D --> E[(FAISS per-document index)]
    Q[Gradio question] --> S[Class / subject / chapter scope]
    S --> F[One query embedding]
    F --> E
    E --> G[Global top-k ranking and document/page citations]
    G --> H[Grounded prompt]
    H --> I[Configurable LLM provider]
    I --> J[Answer and source explorer]
```

## Quick start (Windows, Python 3.11 recommended)

```powershell
git clone https://github.com/22CS053DHRUVI/EduQuest.git
cd EduQuest
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Linux/macOS: use python3.11 -m venv .venv, source .venv/bin/activate and cp .env.example .env.

### Model configuration

**LM Studio (default):** load an instruction-tuned model (e.g. Mistral-7B-Instruct GGUF Q4_K_M), start the local server and run curl.exe http://127.0.0.1:1234/v1/models. Set LLM_MODEL to the exact model ID in .env. If authentication is enabled, set LLM_API_KEY. Never expose LM Studio publicly.

The default `LMSTUDIO_API=native` uses LM Studio's native `/api/v1/chat` endpoint (requires LM Studio 0.4.0 or later). Keep `LLM_BASE_URL=http://127.0.0.1:1234/v1`; EduQuest derives the native URL. For Qwen3.5 use `LMSTUDIO_REASONING=off` to avoid spending the generation budget on thinking. Models that do not accept explicit reasoning controls can use `LMSTUDIO_REASONING=auto` (the request omits the reasoning field). Older installations can use `LMSTUDIO_API=compatible` to select the original OpenAI-compatible endpoint; reasoning control is not applied in that mode. Set an explicit model ID. Native requests are stateless and do not enable tool integrations. Token statistics are logged without prompt or document content. Empty model output is reported as a generation error, not a citation warning.

**Transformers:** install requirements-transformers.txt and set LLM_PROVIDER=transformers. The default HF_MODEL is mistralai/Mistral-7B-Instruct-v0.1. Four-bit mode requires compatible CUDA/PyTorch/bitsandbytes. Full precision needs substantial memory; this provider is experimental.

**Hosted APIs:** set LLM_PROVIDER=openai_compatible, HTTPS LLM_BASE_URL, LLM_MODEL and LLM_API_KEY. Retrieved library excerpts will be sent to the provider. Review its data policies and document rights. Private PDF processing with hosted models is disabled unless explicitly opted in.

### Dataset and launch

NCERT PDFs are not included in this public repository. Follow [dataset setup](data/README.md) or use your private PDFs. Place the ncert folder inside data/.

```powershell
python -m scripts.check_connection
python -m scripts.build_index
python app.py
```

Open http://127.0.0.1:7860. Index creation is optional; library indexes are also built lazily. Upload mode indexes private PDFs in memory, though Gradio may retain temporary upload files.

### Retrieval scopes

- **All chapters in a subject (default):** search every eligible chapter PDF for the chosen class and subject.
- **Specific chapter:** search a single selected PDF, including explicitly selected supplements.
- **All subjects in a class:** search across available chapter PDFs for that class.
- **My PDF:** private upload, local mode only.

The query is embedded once, each eligible normalized FAISS IndexFlatIP is searched for its local top-k, and results are sorted by score across documents before taking the global top-k. Source IDs now include document, class, subject, chapter and PDF page metadata. Known supplements (answer keys, preliminary pages and an appendix) in the recovered collection are excluded from broad scopes; other PDFs remain searchable. Verified filename aliases make coded Class XII physics chapter names readable. The catalog's original keys remain unchanged.

Existing disk indexes are reused because the embedding model, chunker and cache-key format are unchanged. A bounded 64-entry in-process cache avoids repeatedly reading unchanged indexes; first searches may be slower. Uploads bypass the cache. Subject and class searches cost more as the number of documents increases; no reranker or automatic scope expansion is enabled.

Regression example: choose Class 12 / Physics / All chapters in a subject and ask for the image of a 4 cm object 30 cm from a convex lens of focal length 20 cm. Expected image distance +60 cm, magnification -2, height -8 cm, real/inverted/enlarged. The recovered collection includes Ray Optics (Part-II/leph201.pdf). Actual live retrieval and answer accuracy require local testing.

### Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest -q
```

Core tests cover catalog discovery, invalid FAISS IDs, context budgeting, abstention, citation handling, mocked native LM Studio requests and response handling, strict scope filtering, global ranking with one embedding, distinct document citations and in-process cache invalidation. Similarity is not calibrated confidence; citation IDs are checked for membership, not entailment. OCR and full chapter summarization are not implemented.

## Deployment preparation

Dockerfile is included for future deployment, not a production-ready service. Build with docker build -t eduquest . Use a rights-cleared corpus, server-side secrets, hosted inference or accessible inference server, rate limits and reverse proxy authentication. APP_MODE=demo disables private uploads. Secure user accounts, monitoring, end-to-end model evaluation, and actual public deployment remain follow-up work. Do not commit .env, textbooks, or indexes.

## Status

Initial refactor for local integration testing. The prepared implementation passed five unit tests before publication; live FAISS/MPNet retrieval, LM Studio generation, full dependency compatibility and deployment must still be tested. No agents are included.
