# ASR WebSocket Client and Server

A WebSocket-based audio transcription service that connects to vLLM's OpenAI-compatible API.

## Usage

### 1. Start vLLM Server

```bash
vllm serve Qwen/Qwen3-ASR-1.7B \
    --host 0.0.0.0 \
    --port 8000
```

### 2. Start WebSocket Server

```bash
python server.py --config config.yaml
```

### 3. Run Client

```bash
python client.py --config config.yaml --audio /path/to/audio.wav
```
