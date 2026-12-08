# Ask My PDF

A session-based RAG chatbot for asking questions across PDF documents. It uses
LangChain document loading, text splitting and prompt/output components,
OpenAI embeddings and chat completions, and an in-memory FAISS vector index.
The answer styles support enterprise, legal, and education workflows.

## Features

- Upload and search one or more PDFs.
- Retrieve relevant document chunks with FAISS similarity search.
- Ground responses in retrieved excerpts and show source filename/page citations.
- Keep recent chat context for follow-up questions.
- Tailor response style for enterprise, legal, or education use.
- Keep document indexes in memory; no index or chat history is written to disk.

## Requirements

- Python 3.10 or later
- An OpenAI API key with access to the configured embedding and chat models

## Run locally

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` in `.env`, then start the app:

```powershell
streamlit run app.py
```

You can instead paste the key into the sidebar at runtime. Optional model
overrides are `OPENAI_CHAT_MODEL` and `OPENAI_EMBEDDING_MODEL`.

## How it works

1. Uploaded PDFs are read page-by-page with PyPDF.
2. Pages are split into overlapping chunks and embedded.
3. FAISS retrieves the five most relevant chunks for a question.
4. A LangChain prompt passes retrieved excerpts and recent chat context to the
   chat model. The prompt directs the model to treat document content as
   untrusted data and to say when evidence is insufficient.
5. The response is shown with the filenames and page numbers of retrieved
   chunks.

Scanned/image-only PDFs need OCR before upload. This prototype does not perform
OCR.

## Privacy and production use

PDF text is sent to OpenAI for embeddings and answer generation. Do not upload
confidential, regulated, or privileged material unless your organization has
approved that provider and configuration. The app does not persist uploaded
files or the FAISS index, but it is not a production enterprise deployment:
authentication, tenant isolation, access controls, audit logging, retention
policies, and model/provider governance must be designed before deployment.
Legal-style responses are informational and are not legal advice.
