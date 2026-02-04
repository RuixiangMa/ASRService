"""ASR Services Package.

Provides ASR model support with unified interfaces through abstract base classes.

Modules:
    core: Core implementations including ASR services and abstract base class
    cli: WebSocket client for audio transcription
"""

from .core.base import ASRService
from .core import VibeVoiceASRService, Qwen3ASRService, create_asr_service
from .__main__ import main

__all__ = [
    "ASRService",
    "VibeVoiceASRService",
    "Qwen3ASRService",
    "create_asr_service",
    "main",
]
