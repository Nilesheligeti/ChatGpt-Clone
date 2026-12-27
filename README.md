# Chatbot

A locally powered AI chatbot built with Python, Streamlit, and Ollama. It lets you chat with language models running on your own computer through a clean Streamlit interface, without paid APIs or cloud services.

## Project overview

The app is a small Streamlit frontend (`app.py`) backed by the `chatbot` package. The frontend handles layout, sidebar settings, session state, and streaming display. The `chatbot` package validates settings, manages conversation state, and talks to a local Ollama server over HTTP.

Conversation history lives only in the current Streamlit session. Requests are sent to Ollama's `/api/chat` endpoint with `stream: true`, and text chunks are displayed as they arrive.

## Features

- Streaming chat responses from a local Ollama model
- Multi-turn conversation memory within the current browser session
- Sidebar settings:
  - AI model selector
  - Temperature / Creativity slider (0.0 to 1.0, default 0.7)
  - Editable system prompt
  - Clear Chat button
- Session-only history: refreshing or clearing resets the conversation; nothing is stored in a database
- Ollama health check with clear offline guidance (`ollama serve` and model pull hints)
- Input validation for empty prompts, blank system prompts, and overly long messages
- Context budgeting that leaves out the oldest complete turns when history grows too large, with a visible note
- Specific error handling for:
  - missing models (HTTP 404)
  - rejected requests (HTTP 400), authentication/authorization failures (HTTP 401/403), and server errors (HTTP 5xx)
  - timeouts and connection failures
  - malformed streaming data, empty responses, and interrupted streams
- Error notices and partial replies stay visible in the chat but are not sent back to the model as context
- Environment-based configuration with validation
- Logging that records request metadata and errors without logging prompt or reply text
- Clean, responsive chat UI with a welcome message and developer footer

## Technology stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit (`>=1.60.0,<2.0.0`) |
| HTTP client | requests (`>=2.32.0,<3.0.0`) |
| Local model server | Ollama (`http://localhost:11434` by default) |
| Tests (development only) | pytest (`>=9.0.0,<10.0.0`) |

Python 3.14.2 was used to develop and test this project. No other runtime libraries are required.

## Project structure

```text
recreated-project/
├── .streamlit/
│   └── config.toml         # Minimal light theme colors
├── app.py                  # Streamlit frontend and chat orchestration
├── chatbot/
│   ├── __init__.py
│   ├── chat.py             # Conversation state, validation, context budgeting
│   ├── config.py           # Environment settings and validation
│   └── ollama.py           # Ollama health check and streaming client
├── tests/
│   ├── __init__.py
│   ├── fakes.py
│   ├── test_app_ui.py
│   ├── test_chat.py
│   ├── test_config.py
│   ├── test_live_ollama.py
│   └── test_ollama_client.py
├── pytest.ini
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
└── README.md
```

## Prerequisites

- Python 3.14.2 (the version tested in this project) with `pip`
- [Ollama](https://ollama.com) installed and running locally
- At least one model pulled in Ollama (the default is `qwen2.5:3b`)

## Installation

1. Create and activate a virtual environment from the project folder:

   **Windows PowerShell**

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   **Windows Command Prompt**

   ```bat
   python -m venv .venv
   .venv\Scripts\activate.bat
   ```

   **macOS / Linux**

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. Install the runtime dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

## Ollama setup

1. Install Ollama from <https://ollama.com> and confirm it is available:

   ```bash
   ollama --version
   ```

2. Make sure the Ollama server is running. The desktop app usually starts it automatically. If needed, run:

   ```bash
   ollama serve
   ```

   Keep that terminal open while using the chatbot.

3. Pull the default model:

   ```bash
   ollama pull qwen2.5:3b
   ```

   The sidebar also offers `llama3.2`, `llama3.1`, `llama3`, `mistral`, `gemma2`, and `qwen2.5`. Pull any model you want to use:

   ```bash
   ollama pull mistral
   ```

4. Check installed models:

   ```bash
   ollama list
   ```

## Run the chatbot

From the project folder, with the virtual environment active and Ollama running:

```bash
streamlit run app.py
```

Streamlit opens the app in your browser at <http://localhost:8501> by default. If Ollama is not reachable, the app shows setup instructions instead of the chat input.

## Configuration

All settings are optional. Defaults match the original local setup.

| Environment variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL. Must be an `http://` or `https://` URL with a host, valid port, and no query string or fragment. |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Default model shown first in the sidebar. |
| `OLLAMA_MODELS` | 7 built-in models | Comma-separated list of models shown in the sidebar. The default model is always included first. |
| `OLLAMA_HEALTH_TIMEOUT_SECONDS` | `3.0` | Timeout for the startup health check. |
| `OLLAMA_CHAT_TIMEOUT_SECONDS` | `120` | Timeout for chat requests. |
| `MAX_PROMPT_CHARS` | `4000` | Maximum characters accepted for the system prompt and each user message. |
| `MAX_CONTEXT_CHARS` | `24000` | Character budget for the model request. Must be at least twice `MAX_PROMPT_CHARS`. |
| `LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`). Unrecognized values fall back to `INFO`. |

Invalid configuration values are shown as a configuration error instead of starting the chat.

Example (PowerShell):

```powershell
$env:OLLAMA_MODEL = "llama3.2"
streamlit run app.py
```

Example (macOS / Linux):

```bash
OLLAMA_MODEL=llama3.2 streamlit run app.py
```

## Screenshots

Screenshots are not committed yet. Add them under `docs/screenshots/` and update this section after capturing them.

### Main chat interface

_Placeholder: `docs/screenshots/chatbot-home.png` — empty chat state with welcome message, title card, and sidebar settings._

### Conversation example

_Placeholder: `docs/screenshots/chatbot-conversation.png` — a multi-turn conversation with a streaming reply._

## Tests

Development tests use pytest. Install the development requirements first:

```bash
python -m pip install -r requirements-dev.txt
```

Run the unit and Streamlit UI tests (no Ollama required):

```bash
python -m pytest -m "not integration" -q
```

Run the full suite, including live Ollama tests:

```bash
python -m pytest -q
```

Live tests skip automatically when Ollama is unavailable or the configured model is not installed. The live tests use `OLLAMA_BASE_URL` and `OLLAMA_TEST_MODEL` (default `qwen2.5:3b`).

## Known limitations

- History is session-only; there is no database, login, or saved conversation history.
- The sidebar model list is fixed (or configured through `OLLAMA_MODELS`) and does not auto-detect installed models from Ollama.
- Context trimming uses a character budget, not exact model token counts.
- The Ollama health check runs on every Streamlit rerun, and the chat is hidden while Ollama is unreachable.
- The interface was verified on Streamlit 1.60.0; custom CSS may need adjustment on other Streamlit versions.
- Only `qwen2.5:3b` was tested against a live Ollama server in this environment. Other listed models must be pulled and are not live-tested here.
- Network failures, timeouts, and malformed streams are covered by automated fake-transport tests rather than by forcibly stopping a live Ollama server.
- This is a single-user local app with no authentication, rate limiting, or multi-user isolation.
- Browser verification covered one desktop Chromium viewport; mobile and screen-reader testing have not been performed.

## Future improvements

- Auto-detect installed Ollama models using `/api/tags`
- Add conversation export or optional local persistence
- Use token-aware context budgeting for model-specific limits
- Add responsive/mobile and accessibility testing
- Add screenshots and a chosen license before publishing

## Developer

- **Developer:** Eligeti Nilesh
- **GitHub username:** `Nilesheligeti`

## Attribution and license

This project was built by following the AI School of India tutorial project **"Build a ChatGPT-like chatbot using Python, Streamlit and Ollama" (Video 1 Bonus Project)**. Credit for the original tutorial concept and materials belongs to AI School of India. Tutorial branding has been removed from the application interface, and this attribution is kept in the documentation.

No license file is included in this repository yet. Choose and add an appropriate license (or confirm the original tutorial's terms) before publishing publicly.
