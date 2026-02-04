"""ASR Service Abstract Base Class.

Defines the unified interface for ASR services, supporting different ASR models
with different API endpoints and parameter formats for transcription.
"""

from abc import ABC, abstractmethod
from typing import Optional

import aiohttp
import structlog

logger = structlog.get_logger(__name__)


class ASRServiceError(Exception):
    """Base exception for ASR service errors."""
    def __init__(self, message: str, details: Optional[dict] = None):
        super().__init__(message)
        self.details = details or {}


class ASRInitializationError(ASRServiceError):
    """Exception raised when service initialization fails."""
    pass


class ASRTranscriptionError(ASRServiceError):
    """Exception raised when transcription fails."""
    pass


class ASRService(ABC):
    """Abstract Base Class for ASR services.

    Provides a unified interface for ASR services. Subclasses must implement:
    - initialize: Initialize the service
    - cleanup: Cleanup resources
    - transcribe: Transcribe audio
    - get_service_name: Get service name

    Supports async context manager protocol for automatic resource management.
    
    Example:
        async with VibeVoiceASRService(api_base, model) as service:
            result = await service.transcribe(audio_data)
    
    Supported configuration parameters:
        api_base: vLLM API base URL
        model: Model name
        api_key: API key (optional)
        max_tokens: Maximum generated tokens
        temperature: Generation temperature
    """

    def __init__(
        self,
        api_base: str,
        model: str,
        api_key: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ):
        """Initialize the ASR service.

        Args:
            api_base: vLLM API base URL
            model: Model name
            api_key: API key (optional)
            max_tokens: Maximum generated tokens (default: 1024)
            temperature: Generation temperature (default: 0.0)
        """
        self.api_base = api_base.rstrip("/") if api_base else ""
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.session: Optional[aiohttp.ClientSession] = None
        self.system_prompt: Optional[str] = None
        self._initialized = False

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the service.

        Create HTTP session, establish connection to vLLM API.
        Subclasses must implement this method to create appropriate session.
        
        Raises:
            ASRInitializationError: If initialization fails
        """
        pass

    @abstractmethod
    async def cleanup(self) -> None:
        """Cleanup resources.

        Close HTTP session, release resources.
        Subclasses must implement this method to properly close the session.
        """
        pass

    @abstractmethod
    async def transcribe(
        self,
        audio_data: bytes,
        sample_rate: int = 24000,
        context_info: Optional[str] = None,
    ) -> dict:
        """Transcribe audio data.

        Args:
            audio_data: Raw audio bytes data
            sample_rate: Audio sample rate (default: 24000)
            context_info: Optional context information (e.g., hotwords, speaker names)

        Returns:
            Dictionary containing transcription result, typically includes 'text' field
            
        Raises:
            ASRTranscriptionError: If transcription fails
        """
        pass

    @abstractmethod
    def get_service_name(self) -> str:
        """Get service name.

        Returns:
            Service name string for logging and debugging
        """
        pass

    async def __aenter__(self):
        """Async context manager entry.
        
        Returns:
            self
        """
        await self.initialize()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit.
        
        Ensures proper cleanup of resources.
        """
        await self.cleanup()
        return False

    def set_system_prompt(self, prompt: Optional[str]) -> None:
        """Set the system prompt.

        Args:
            prompt: System prompt content, None to clear
        """
        self.system_prompt = prompt
        logger.info("System prompt updated", has_prompt=bool(prompt), preview=prompt[:100] if prompt else None)

    def __repr__(self) -> str:
        """Return string representation of the service.

        Returns:
            Service description string
        """
        return (
            f"{self.__class__.__name__}(api_base='{self.api_base}', "
            f"model='{self.model}', system_prompt={bool(self.system_prompt)})"
        )
