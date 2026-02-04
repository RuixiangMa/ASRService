"""ASR CLI Module.

Provides WebSocket client for audio transcription."""

from .client import ASRClient, load_hotwords_from_config, load_system_prompt_from_config, main as client_main

__all__ = ["ASRClient", "load_hotwords_from_config", "load_system_prompt_from_config", "client_main"]
