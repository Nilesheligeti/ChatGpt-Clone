# Chatbot — Local AI Assistant

A locally powered AI chatbot built with **Python, Streamlit, and Ollama**. Run and interact with large language models directly on your computer without paid API keys or cloud-based inference.

## Overview

Chatbot provides a lightweight conversational interface for interacting with locally hosted LLMs. It supports streaming responses, multi-turn conversations, configurable model parameters, and session-based conversation history.

The application communicates with Ollama through its REST API, making it possible to experiment with different language models while keeping inference on your local machine.

## Key Features

- **Local LLM Inference** — Run AI models locally using Ollama.
- **Real-time Streaming** — Display generated responses as they arrive.
- **Conversation Memory** — Maintain context across multiple messages within a session.
- **Multiple Model Support** — Switch between configured Ollama models.
- **Customizable AI Behavior** — Adjust temperature and system prompts.
- **Context Management** — Trim older conversation turns when the configured context budget is exceeded.
- **Error Handling** — Handle connection failures, timeouts, unavailable models, and interrupted responses.
- **Privacy-conscious Logging** — Record request metadata without logging conversation text.
- **No Paid APIs** — No API subscription is required for local inference.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| Streamlit | Interactive web interface |
| Ollama | Local LLM inference |
| REST API | Model communication |
| Requests | HTTP client and streaming |
| Pytest | Automated testing |

## Architecture

```text
         User
           │
           ▼
   Streamlit Interface
         app.py
           │
           ▼
   Chat Management Layer
           │
           ├── Input Validation
           ├── Conversation History
           └── Context Management
           │
           ▼
      Ollama Client
           │
           ▼
   Local Ollama Server
     localhost:11434
           │
           ▼
     Local LLM Model
           │
           ▼
    Streaming Response
```

## Project Structure

```text
chatbot/
├── .streamlit/
│   └── config.toml
├── app.py
├── chatbot/
│   ├── __init__.py
│   ├── chat.py
│   ├── config.py
│   └── ollama.py
├── tests/
│   ├── test_app_ui.py
│   ├── test_chat.py
│   ├── test_config.py
│   ├── test_live_ollama.py
│   └── test_ollama_client.py
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
├── .gitignore
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Nilesheligeti/Chatbot.git
cd Chatbot
```

### 2. Create a virtual environment

**Windows**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Install and configure Ollama

Download Ollama from [ollama.com](https://ollama.com).

Pull the default model:

```bash
ollama pull qwen2.5:3b
```

Verify installed models:

```bash
ollama list
```

If the Ollama server is not running:

```bash
ollama serve
```

### 5. Run the application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## Supported Models

The default configuration includes:

- Qwen 2.5
- Llama 3.2
- Llama 3.1
- Llama 3
- Mistral
- Gemma 2

Models must be available in your local Ollama installation before use. Additional models can be configured through environment variables.

## Configuration

The application supports environment-based configuration.

| Variable | Default |
|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` |
| `OLLAMA_MODEL` | `qwen2.5:3b` |
| `OLLAMA_HEALTH_TIMEOUT_SECONDS` | `3` |
| `OLLAMA_CHAT_TIMEOUT_SECONDS` | `120` |
| `MAX_PROMPT_CHARS` | `4000` |
| `MAX_CONTEXT_CHARS` | `24000` |
| `LOG_LEVEL` | `INFO` |

Example:

```powershell
$env:OLLAMA_MODEL = "llama3.2"
streamlit run app.py
```

## Testing

Install development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Run tests without requiring a live Ollama server:

```bash
python -m pytest -m "not integration" -q
```

Run the complete test suite, including live integration tests when Ollama and the configured model are available:

```bash
python -m pytest -q
```

## Screenshots

Screenshots will be added after capturing the running application.

## Current Limitations

- Conversation history is limited to the active session.
- Installed models are not automatically detected.
- Context management is character-based rather than token-based.
- No authentication or multi-user isolation.
- Mobile and screen-reader compatibility have not been fully verified.

## Future Improvements

- Automatic model discovery using Ollama's `/api/tags` endpoint.
- Persistent conversation history.
- Token-aware context management.
- Conversation export.
- Improved mobile responsiveness and accessibility.
- Support for document-based conversations using RAG.

## What This Project Demonstrates

- Local LLM integration
- REST API communication
- Streaming response handling
- Conversation state management
- Input validation and error handling
- Modular Python application design
- Automated unit and integration testing

## Developer

**Eligeti Nilesh**

B.Tech — Computer Science and Engineering (AI & ML)

- GitHub: [Nilesheligeti](https://github.com/Nilesheligeti)

## Acknowledgement

This project was built by following the AI School of India tutorial on developing a ChatGPT-like chatbot using Python, Streamlit, and Ollama. Credit for the original tutorial concept belongs to AI School of India.

This implementation uses a customized interface and modular application structure.

---

**Built with Python, Streamlit, and locally hosted LLMs.**
