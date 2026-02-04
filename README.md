# ASR WebSocket Server and Client

A WebSocket-based audio transcription service that connects to vLLM's OpenAI-compatible API. Supports multiple ASR models including VibeVoice and Qwen3 with automatic model detection and appropriate API endpoint selection.

## Features

- **WebSocket-based Communication**: Real-time audio transcription via WebSocket connection
- **Multi-Model Support**: Automatically detects and uses appropriate API endpoints for different ASR models
  - VibeVoice models: Uses `/chat/completions` endpoint
  - Qwen3 models: Uses `/audio/transcriptions` endpoint
- **Configuration Management**: All settings centralized in `config.yaml` with command-line override support
- **Hotwords Support**: Improve transcription accuracy with domain-specific vocabulary loaded from configuration
- **System Prompt**: Define transcription behavior with role prompts for session-level context
- **Context Injection**: Pass additional context information (speaker names, technical terms) per request
- **Session Management**: Configure system prompts and maintain session state across multiple transcription requests
- **Structured Logging**: Comprehensive logging with structlog for debugging and monitoring

## Architecture

```
┌─────────────────┐     WebSocket      ┌─────────────────┐
│   ASR Client    │ ◄────────────────► │  WebSocket      │
│  (client.py)    │                    │    Server       │
│                 │                    │  (server.py)    │
└─────────────────┘                    └────────┬────────┘
                                                │
                                                │ HTTP
                                                ▼
                                        ┌─────────────────┐
                                        │   vLLM Server   │
                                        │  (OpenAI API)   │
                                        └─────────────────┘
```

## Installation

### Prerequisites

- Python 3.10+
- vLLM server running with ASR model
- Required packages (install from requirements.txt):

```bash
pip install -r requirements.txt
```

Or install individually:

```bash
pip install structlog websockets aiohttp pyyaml uvicorn starlette
```

## Configuration

### config.yaml

The main configuration file controls all aspects of the service:

```yaml
# vLLM Server Configuration
vllm:
  api_base: "http://localhost:8000/v1"
  model: "microsoft/VibeVoice-ASR"
  api_key: null

# WebSocket Server Configuration
websocket:
  host: "0.0.0.0"
  port: 8001
  ping_interval: 30
  ping_timeout: 10

# ASR Service Parameters
asr:
  max_tokens: 256
  temperature: 0.0
  language: null
  prompt: null

# Audio Processing Parameters
audio:
  sample_rate: 24000
  format: "wav"
  max_duration: 600

# Logging Configuration
logging:
  level: "INFO"
  format: "json"

# CORS Middleware Configuration
cors:
  enabled: true
  allow_origins:
    - "*"
  allow_methods:
    - "*"
  allow_headers:
    - "*"

# Hotwords Configuration
hotwords:
  enabled: true
  words: "hypertension, diabetes, myocardial infarction, ECG, echocardiogram"

# System Prompt Configuration
system_prompt:
  enabled: true
  content: "You are a professional transcription assistant."
```

### Configuration Options

| Section | Parameter | Description | Default |
|---------|-----------|-------------|---------|
| vllm | api_base | vLLM server URL | http://localhost:8000/v1 |
| vllm | model | Model name | microsoft/VibeVoice-ASR |
| vllm | api_key | API key (optional) | null |
| websocket | host | Server bind address | 0.0.0.0 |
| websocket | port | Server port | 8001 |
| asr | max_tokens | Maximum generated tokens | 256 |
| asr | temperature | Generation temperature | 0.0 |
| hotwords | enabled | Enable hotwords | false |
| hotwords | words | Comma-separated hotwords | "" |
| system_prompt | enabled | Enable system prompt | false |
| system_prompt | content | System prompt text | "" |

### Command Line Overrides

Override configuration from command line:

```bash
asr --config config.yaml --host 0.0.0.0 --port 8001
```

## Usage

### 1. Start vLLM Server

**For VibeVoice model:**
```bash
vllm serve microsoft/VibeVoice-ASR \
    --host 0.0.0.0 \
    --port 8000
```

**For Qwen3 model:**
```bash
vllm serve Qwen/Qwen3-ASR-1.7B \
    --host 0.0.0.0 \
    --port 8000
```

### 2. Start WebSocket Server

Basic usage:
```bash
asr
```

Or with custom config file:
```bash
asr --config config.yaml
```

Or with custom port:
```bash
asr --config config.yaml --port 8001
```

Or override vLLM settings:
```bash
asr --api-base http://localhost:8000/v1 --model microsoft/VibeVoice-ASR --port 8001
```

### 3. Run Client

Basic usage:
```bash
asr-client --audio /path/to/audio.wav
```

With custom config:
```bash
asr-client --config config.yaml --audio test.wav
```

With custom hotwords:
```bash
asr-client --audio test.wav --hotwords "custom, hotwords, here"
```

Disable hotwords from config:
```bash
asr-client --audio test.wav --no-hotwords
```

With system prompt:
```bash
asr-client --audio test.wav --system-prompt "You are a medical transcription assistant."
```

With custom WebSocket URI:
```bash
asr-client --uri ws://localhost:8001/ws --audio test.wav
```

## Hotwords Configuration

Hotwords improve transcription accuracy by providing domain-specific vocabulary that the model should recognize.

### Supported Scenarios

**Medical Transcription:**
```yaml
hotwords:
  enabled: true
  words: "hypertension, diabetes, myocardial infarction, ECG, echocardiogram, beta-blocker"
```

**Technical Terms:**
```yaml
hotwords:
  enabled: true
  words: "Transformer, BERT, GPT, Attention, Neural Network, Backpropagation"
```

**Meeting with Speaker Names:**
```yaml
hotwords:
  enabled: true
  words: "John Smith, Sarah Johnson, Project Alpha, Q4 Revenue"
```



