# DocuMind

Ask questions about your own documents. DocuMind answers only when it can show the sentence the answer came from, and says "not found" when it cannot.

*This is a rebuild of an earlier project of mine whose code was lost. Every number below was measured on this version.*

## How it works

```mermaid
flowchart LR
  Q[Question] --> S[FAISS search] --> D[Model drafts an answer<br>and copies a quote]
  D --> M{Code: is the quote<br>in the document?}
  M -->|no| N[Not found]
  M -->|yes| J{Model: does it answer<br>this exact question?}
  J -->|no| N
  J -->|yes| A[Answer + quote + page]
```

- **Checked answers.** Quotes are verified by ordinary code, then a second prompt judges the answer.
- **Works offline and free** with [Ollama](https://ollama.com), or with OpenAI by changing settings.
- **Private.** Every user has separate documents and a separate search index. Logins use JWT, and passwords are stored as scrypt hashes.
- **Built with** FastAPI, LangChain, FAISS, SQLite, React and TypeScript. Reads PDF, .txt and .md files.

## Run it

You need [Ollama](https://ollama.com) and Docker.

```sh
ollama pull gemma4:e2b
ollama pull nomic-embed-text
# PowerShell: $env:JWT_SECRET="any-32-or-more-random-characters!!"
export JWT_SECRET=$(openssl rand -hex 32)
docker compose up --build
```

Open http://localhost:8030 and create an account. The API is described at http://localhost:8030/docs.

On Linux, Ollama must also listen outside localhost: set `OLLAMA_HOST=0.0.0.0`.

To use OpenAI, set `OPENAI_BASE_URL=https://api.openai.com/v1`, `OPENAI_API_KEY`, `CHAT_MODEL`, `EMBED_MODEL`, and `REASONING_EFFORT` to a value your model accepts, or to nothing.

## Results

Measured on my own Windows PC with 16 logical processors, running `gemma4:e2b` in Ollama. Full reports are in `eval/results`.

**Made-up answers: 57% fewer.** I asked 200 questions from [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/), a public test set. Half of them have no answer in the text, so any answer to those is made up. "Usual method" means the same model and the same passages, with one prompt that tells it to say when the answer is missing.

| | Usual method | DocuMind |
|---|---|---|
| Wrong or made-up answers, of 200 | 94 | **40** |
| Made-up answers to unanswerable questions, of 100 | 85 | 34 |
| Right answers to answerable questions, of 100 | 88 | 78 |
| Typical time per question | 1.8 s | 4.0 s |

The checks cost time and some right answers. With 200 questions, the 95% range for the reduction is about 46% to 68%. Prompts were tried out on separate articles, and scoring is plain code, so it also marks a few correct answers as wrong when they are worded differently.

**Search speed over 12,000 chunks**, through the API, including the login check and turning the question into a vector:

| Requests at once | p50 | p95 | p99 | Failed |
|---|---|---|---|---|
| 1 | 54 ms | 70 ms | 112 ms | 0 of 300 |
| 50 | 1.4 s | 1.6 s | 3.0 s | 0 of 1,000 |

Throughput levelled off at about 36 searches per second.

## Tests

```sh
pip install -e ".[dev]"
pytest
```

The tests run the real app against a pretend model server, so they need no AI model. CI also builds the Docker image and checks that it starts.

To repeat the measurements, with Ollama running:

```sh
python eval/hallucination.py
python eval/speed.py
```

## Known limits

- A checked answer can still be wrong, and some questions that could be answered get "not found".
- Scanned PDFs have no text to read. They need text recognition first.
- It runs as a single process with SQLite. Several servers would need a shared database and index.
- Login attempts are not limited. Put it behind a proxy that limits them before opening it to the internet.
- The evaluation uses English Wikipedia paragraphs. Your documents may behave differently.

The evaluation downloads [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) (CC BY-SA 4.0). It is not included here.
