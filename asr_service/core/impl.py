"""ASR Service Implementations.

Provides concrete implementations for different ASR models:
- VibeVoiceASRService: Uses chat/completions endpoint
- Qwen3ASRService: Uses audio/transcriptions endpoint
"""

import base64
from typing import Optional

import aiohttp
import structlog

from .base import ASRService, ASRInitializationError, ASRTranscriptionError

logger = structlog.get_logger(__name__)


class VibeVoiceASRService(ASRService):
    """VibeVoice ASR service implementation.

    Uses vLLM's /chat/completions endpoint for audio transcription.
    Supports system_prompt and context_info to improve transcription accuracy.
    """

    async def initialize(self) -> None:
        """Initialize VibeVoice ASR service.

        Create HTTP session for communication with vLLM API.
        
        Raises:
            ASRInitializationError: If session creation fails
        """
        try:
            timeout = aiohttp.ClientTimeout(total=30)
            self.session = aiohttp.ClientSession(timeout=timeout)
            self._initialized = True
            logger.info("VibeVoice ASR service initialized", api_base=self.api_base, model=self.model)
        except Exception as e:
            logger.error("Failed to initialize VibeVoice ASR service", error=str(e))
            raise ASRInitializationError(f"Failed to create HTTP session: {e}", details={"error": str(e)})

    async def cleanup(self) -> None:
        """Cleanup VibeVoice ASR service resources.

        Close HTTP session.
        """
        if self.session:
            try:
                await self.session.close()
                logger.info("VibeVoice ASR service cleaned up")
            except Exception as e:
                logger.error("Error during VibeVoice ASR cleanup", error=str(e))
            finally:
                self.session = None
                self._initialized = False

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
            Dictionary containing transcription result

        Raises:
            ASRTranscriptionError: If transcription fails
        """
        if not self.session or not self._initialized:
            raise ASRTranscriptionError("Session not initialized. Call initialize() first.")

        if not audio_data:
            raise ASRTranscriptionError("Empty audio data provided")

        audio_base64 = base64.b64encode(audio_data).decode("utf-8")

        messages = []

        if self.system_prompt:
            messages.append({
                "role": "system",
                "content": self.system_prompt
            })

        messages.append({
            "role": "user",
            "content": [
                {
                    "type": "input_audio",
                    "input_audio": {
                        "data": audio_base64,
                        "format": "wav",
                    }
                }
            ]
        })

        if context_info and context_info.strip():
            messages.append({
                "role": "user",
                "content": f"Additional context for transcription: {context_info.strip()}"
            })

        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }

        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            async with self.session.post(
                f"{self.api_base}/chat/completions",
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=60),
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    error_msg = f"API error: {response.status} - {error_text}"
                    logger.error("VibeVoice ASR API error", status=response.status, error=error_text)
                    raise ASRTranscriptionError(error_msg, details={"status": response.status, "error": error_text})

                result = await response.json()

                if "error" in result:
                    error_msg = result["error"].get("message", "Unknown error")
                    logger.error("VibeVoice ASR error in response", error=error_msg)
                    raise ASRTranscriptionError(f"vLLM API error: {error_msg}", details=result["error"])

                if "choices" not in result:
                    logger.error("Unexpected API response format", response=result)
                    raise ASRTranscriptionError(
                        "Unexpected API response format: missing 'choices' field",
                        details={"response": result}
                    )

                content = result["choices"][0]["message"]["content"]
                logger.info("VibeVoice ASR transcription successful", text_length=len(content))
                return {"text": content}
                
        except aiohttp.ClientError as e:
            logger.error("VibeVoice ASR client error", error=str(e))
            raise ASRTranscriptionError(f"Network error during transcription: {e}", details={"error": str(e)})

    def get_service_name(self) -> str:
        """Get service name.

        Returns:
            "vibevoice"
        """
        return "vibevoice"


class Qwen3ASRService(ASRService):
    """Qwen3 ASR service implementation.

    Uses vLLM's /audio/transcriptions endpoint for audio transcription.
    Note: Qwen3 does not support system_prompt and context_info parameters.
    """

    async def initialize(self) -> None:
        """Initialize Qwen3 ASR service.

        Create HTTP session for communication with vLLM API.
        
        Raises:
            ASRInitializationError: If session creation fails
        """
        try:
            timeout = aiohttp.ClientTimeout(total=30)
            self.session = aiohttp.ClientSession(timeout=timeout)
            self._initialized = True
            logger.info("Qwen3 ASR service initialized", api_base=self.api_base, model=self.model)
        except Exception as e:
            logger.error("Failed to initialize Qwen3 ASR service", error=str(e))
            raise ASRInitializationError(f"Failed to create HTTP session: {e}", details={"error": str(e)})

    async def cleanup(self) -> None:
        """Cleanup Qwen3 ASR service resources.

        Close HTTP session.
        """
        if self.session:
            try:
                await self.session.close()
                logger.info("Qwen3 ASR service cleaned up")
            except Exception as e:
                logger.error("Error during Qwen3 ASR cleanup", error=str(e))
            finally:
                self.session = None
                self._initialized = False

    async def transcribe(
        self,
        audio_data: bytes,
        sample_rate: int = 24000,
        context_info: Optional[str] = None,
    ) -> dict:
        """Transcribe audio data.

        Note: Qwen3 ASR does not support context_info parameter.

        Args:
            audio_data: Raw audio bytes data
            sample_rate: Audio sample rate (default: 24000)
            context_info: This parameter is ignored

        Returns:
            Dictionary containing transcription result

        Raises:
            ASRTranscriptionError: If transcription fails
        """
        if not self.session or not self._initialized:
            raise ASRTranscriptionError("Session not initialized. Call initialize() first.")

        if not audio_data:
            raise ASRTranscriptionError("Empty audio data provided")

        logger.info("Preparing Qwen3 ASR request", model=self.model, audio_size=len(audio_data))

        if context_info and context_info.strip():
            logger.info("Qwen3 ASR does not support context_info, ignoring")

        form_data = aiohttp.FormData()
        form_data.add_field('file',
                           audio_data,
                           filename='audio.wav',
                           content_type='audio/wav')
        form_data.add_field('model', self.model)
        form_data.add_field('response_format', 'json')
        if self.temperature > 0:
            form_data.add_field('temperature', str(self.temperature))

        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            async with self.session.post(
                f"{self.api_base}/audio/transcriptions",
                data=form_data,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=60),
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    error_msg = f"API error: {response.status} - {error_text}"
                    logger.error("Qwen3 ASR API error", status=response.status, error=error_text)
                    raise ASRTranscriptionError(error_msg, details={"status": response.status, "error": error_text})

                result = await response.json()

                if "error" in result:
                    error_msg = result["error"].get("message", "Unknown error")
                    logger.error("Qwen3 ASR error in response", error=error_msg)
                    raise ASRTranscriptionError(f"Qwen3 API error: {error_msg}", details=result["error"])

                text = result.get("text", "")
                usage = result.get("usage", {})
                logger.info("Qwen3 ASR transcription successful", text_length=len(text))
                return {
                    "text": text,
                    "usage": usage
                }
                
        except aiohttp.ClientError as e:
            logger.error("Qwen3 ASR client error", error=str(e))
            raise ASRTranscriptionError(f"Network error during transcription: {e}", details={"error": str(e)})

    def get_service_name(self) -> str:
        """Get service name.

        Returns:
            "qwen3"
        """
        return "qwen3"


def create_asr_service(config) -> ASRService:
    """Create appropriate ASR service based on configuration.

    Args:
        config: Config object containing vllm configuration

    Returns:
        ASRService instance (VibeVoiceASRService or Qwen3ASRService)
    """
    model = config.vllm.model.lower()

    if "qwen" in model:
        logger.info("Creating Qwen3 ASR service", model=config.vllm.model)
        return Qwen3ASRService(
            api_base=config.vllm.api_base,
            model=config.vllm.model,
            api_key=config.vllm.api_key,
            max_tokens=config.asr.max_tokens,
            temperature=config.asr.temperature,
        )
    else:
        logger.info("Creating VibeVoice ASR service", model=config.vllm.model)
        return VibeVoiceASRService(
            api_base=config.vllm.api_base,
            model=config.vllm.model,
            api_key=config.vllm.api_key,
            max_tokens=config.asr.max_tokens,
            temperature=config.asr.temperature,
        )
