# code-space-test
testing code space cost

## Architecture

- Frontend: local web UI in local.html (served by FastAPI)
- Backend: FastAPI service in api.py
- Integration: realtime.html calls backend endpoints /local/start and /local/audio-turn
- LLM: OpenAI Chat Completions API
- STT: OpenAI Audio Transcriptions API (paid)
- TTS: OpenAI Audio Speech API (paid)

## Run locally

Backend (serves frontend and API):

```bash
/workspaces/code-space-test/.venv/bin/python -m uvicorn api:app --host 0.0.0.0 --port 8000
```

Useful URLs:

- Frontend (main): http://127.0.0.1:8000/
- Frontend (explicit): http://127.0.0.1:8000/local
- Backend API: http://127.0.0.1:8000
- Backend docs: http://127.0.0.1:8000/docs

## Configuration

- Set OPENAI_API_KEY in .env.
- Optional provider controls:
	- STT_PROVIDER=openai|local
	- TTS_PROVIDER=openai|local
	- STT_LOCAL_FALLBACK=0|1
	- OPENAI_TTS_MODEL, OPENAI_TTS_VOICE, OPENAI_TTS_FORMAT

## VS Code tasks

You can run the backend from VS Code tasks:

- `Run Backend`
