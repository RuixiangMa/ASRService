#!/usr/bin/env python3
"""
A WebSocket server that connects to vLLM's OpenAI-compatible API for audio transcription.
"""

import asyncio
import json
import os
import base64
import argparse
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from abc import ABC, abstractmethod

import aiohttp
import websockets
import structlog
import yaml
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect
from starlette.exceptions import HTTPException
from starlette.middleware.cors import CORSMiddleware

logger = structlog.get_logger(__name__)


@dataclass
class VLLMConfig:
    api_base: str = "http://localhost:8000/v1"
    model: str = "Qwen/Qwen3-ASR-1.7B"
    api_key: Optional[str] = None

@dataclass
class WebSocketConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    ping_interval: int = 30
    ping_timeout: int = 10


@dataclass
class ASRConfig:
    max_tokens: int = 1024
    temperature: float = 0.0
    language: Optional[str] = None
    prompt: Optional[str] = None


@dataclass
class AudioConfig:
    sample_rate: int = 24000
    format: str = "wav"
    max_duration: int = 600


@dataclass
class LoggingConfig:
    level: str = "INFO"
    format: str = "json"


@dataclass
class CORSConfig:
    enabled: bool = True
    allow_origins: list = field(default_factory=lambda: ["*"])
    allow_methods: list = field(default_factory=lambda: ["*"])
    allow_headers: list = field(default_factory=lambda: ["*"])


@dataclass
class Config:
    vllm: VLLMConfig = field(default_factory=VLLMConfig)
    websocket: WebSocketConfig = field(default_factory=WebSocketConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    cors: CORSConfig = field(default_factory=CORSConfig)


def load_config(config_path: Optional[str] = None) -> Config:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = os.environ.get(
            "CONFIG_PATH",
            Path(__file__).parent / "config.yaml"
        )

    config = Config()

    if config_path and Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            yaml_config = yaml.safe_load(f) or {}

        if "vllm" in yaml_config:
            vllm_data = yaml_config["vllm"]
            config.vllm = VLLMConfig(
                api_base=vllm_data.get("api_base", config.vllm.api_base),
                model=vllm_data.get("model", config.vllm.model),
                api_key=vllm_data.get("api_key", config.vllm.api_key),
            )

        if "websocket" in yaml_config:
            ws_data = yaml_config["websocket"]
            config.websocket = WebSocketConfig(
                host=ws_data.get("host", config.websocket.host),
                port=ws_data.get("port", config.websocket.port),
                ping_interval=ws_data.get("ping_interval", config.websocket.ping_interval),
                ping_timeout=ws_data.get("ping_timeout", config.websocket.ping_timeout),
            )

        if "asr" in yaml_config:
            asr_data = yaml_config["asr"]
            config.asr = ASRConfig(
                max_tokens=asr_data.get("max_tokens", config.asr.max_tokens),
                temperature=asr_data.get("temperature", config.asr.temperature),
                language=asr_data.get("language", config.asr.language),
                prompt=asr_data.get("prompt", config.asr.prompt),
            )

        if "audio" in yaml_config:
            audio_data = yaml_config["audio"]
            config.audio = AudioConfig(
                sample_rate=audio_data.get("sample_rate", config.audio.sample_rate),
                format=audio_data.get("format", config.audio.format),
                max_duration=audio_data.get("max_duration", config.audio.max_duration),
            )

        if "logging" in yaml_config:
            log_data = yaml_config["logging"]
            config.logging = LoggingConfig(
                level=log_data.get("level", config.logging.level),
                format=log_data.get("format", config.logging.format),
            )

        if "cors" in yaml_config:
            cors_data = yaml_config["cors"]
            config.cors = CORSConfig(
                enabled=cors_data.get("enabled", config.cors.enabled),
                allow_origins=cors_data.get("allow_origins", config.cors.allow_origins),
                allow_methods=cors_data.get("allow_methods", config.cors.allow_methods),
                allow_headers=cors_data.get("allow_headers", config.cors.allow_headers),
            )

        logger.info("Configuration loaded", config_path=str(config_path))
    else:
        logger.warning("Configuration file not found, using defaults")

    return config


class ASRService(ABC):
    """Abstract base class for ASR services, supporting different ASR models with different API endpoints and parameter formats."""
    
    def __init__(self, api_base: str, model: str, api_key: Optional[str] = None,
                 max_tokens: int = 1024, temperature: float = 0.0):
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.session: Optional[aiohttp.ClientSession] = None
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the service, creating HTTP session."""
        pass
    
    @abstractmethod
    async def cleanup(self) -> None:
        """Cleanup resources, close HTTP session."""
        pass
    
    @abstractmethod
    async def transcribe(self, audio_data: bytes, sample_rate: int = 24000) -> dict:
        """Transcribe audio data."""
        pass
    
    @abstractmethod
    def get_service_name(self) -> str:
        """Get service name."""
        pass


class VibeVoiceASRService(ASRService):
    """VibeVoice ASR service implementation using chat/completions endpoint."""
    
    async def initialize(self) -> None:
        self.session = aiohttp.ClientSession()
        logger.info("VibeVoice ASR service initialized", api_base=self.api_base, model=self.model)
    
    async def cleanup(self) -> None:
        if self.session:
            await self.session.close()
            self.session = None
        logger.info("VibeVoice ASR service cleaned up")
    
    async def transcribe(self, audio_data: bytes, sample_rate: int = 24000) -> dict:
        if not self.session:
            raise RuntimeError("Session not initialized")
        
        audio_base64 = base64.b64encode(audio_data).decode("utf-8")
        
        logger.info("Preparing VibeVoice ASR request", model=self.model, audio_size=len(audio_data))
        
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "audio_url",
                            "audio_url": {
                                "url": f"data:audio/wav;base64,{audio_base64}",
                                "target_sr": sample_rate,
                            }
                        }
                    ]
                }
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        
        async with self.session.post(
            f"{self.api_base}/chat/completions",
            json=payload,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                raise RuntimeError(f"API error: {response.status} - {error_text}")
            
            result = await response.json()
            
            if "error" in result:
                error_msg = result["error"].get("message", "Unknown error")
                raise RuntimeError(f"vLLM API error: {error_msg}")
            
            if "choices" not in result:
                raise RuntimeError(f"Unexpected API response format: {result}")
            
            content = result["choices"][0]["message"]["content"]
            return {"text": content}
    
    def get_service_name(self) -> str:
        return "vibevoice"


class Qwen3ASRService(ASRService):
    """Qwen3 ASR service implementation using audio/transcriptions endpoint."""
    
    async def initialize(self) -> None:
        self.session = aiohttp.ClientSession()
        logger.info("Qwen3 ASR service initialized", api_base=self.api_base, model=self.model)
    
    async def cleanup(self) -> None:
        if self.session:
            await self.session.close()
            self.session = None
        logger.info("Qwen3 ASR service cleaned up")
    
    async def transcribe(self, audio_data: bytes, sample_rate: int = 24000) -> dict:
        if not self.session:
            raise RuntimeError("Session not initialized")
        
        logger.info("Preparing Qwen3 ASR request", model=self.model, audio_size=len(audio_data))
        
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
        
        async with self.session.post(
            f"{self.api_base}/audio/transcriptions",
            data=form_data,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                raise RuntimeError(f"API error: {response.status} - {error_text}")
            
            result = await response.json()
            
            if "error" in result:
                error_msg = result["error"].get("message", "Unknown error")
                raise RuntimeError(f"Qwen3 API error: {error_msg}")
            
            text = result.get("text", "")
            usage = result.get("usage", {})
            return {
                "text": text,
                "usage": usage
            }
    
    def get_service_name(self) -> str:
        return "qwen3"


def create_asr_service(config: Config) -> ASRService:
    """Factory function to create appropriate ASR service based on configuration."""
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
        logger.info("Creating ASR service", model=config.vllm.model)
        return ASRService(
            api_base=config.vllm.api_base,
            model=config.vllm.model,
            api_key=config.vllm.api_key,
            max_tokens=config.asr.max_tokens,
            temperature=config.asr.temperature,
        )


class ASRService:
    """ASR service that connects to vLLM OpenAI-compatible API."""

    def __init__(
        self,
        api_base: str,
        model: str,
        api_key: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ):
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.session: Optional[aiohttp.ClientSession] = None

    async def init_session(self):
        """Initialize aiohttp session."""
        self.session = aiohttp.ClientSession()

    async def close_session(self):
        """Close aiohttp session."""
        if self.session:
            await self.session.close()
            self.session = None

    async def transcribe(self, audio_data: bytes, sample_rate: int = 24000) -> dict:
        """
        Send audio to vLLM API for transcription via chat completions.

        Args:
            audio_data: Raw audio bytes
            sample_rate: Audio sample rate

        Returns:
            Transcription result dict
        """
        if not self.session:
            raise RuntimeError("Session not initialized")

        audio_base64 = base64.b64encode(audio_data).decode("utf-8")

        logger.info("Preparing vLLM request", model=self.model, audio_size=len(audio_data))

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "audio_url",
                            "audio_url": {
                                "url": f"data:audio/wav;base64,{audio_base64}",
                            }
                        }
                    ]
                }
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }

        logger.info("Request payload prepared")

        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
            logger.info("Using API key authentication")
        else:
            logger.info("No API key configured, proceeding without authentication")

        async with self.session.post(
            f"{self.api_base}/chat/completions",
            json=payload,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                raise RuntimeError(f"API error: {response.status} - {error_text}")

            result = await response.json()
            logger.info("Full vLLM response", result=result)

            # Check if the response is an error
            if "error" in result:
                error_msg = result["error"].get("message", "Unknown error")
                logger.error("vLLM API error", error=error_msg, error_details=result["error"])
                raise RuntimeError(f"vLLM API error: {error_msg}")

            # Check if the response has the expected structure
            if "choices" not in result:
                logger.error("Unexpected response format: missing 'choices' field", result_keys=list(result.keys()) if isinstance(result, dict) else "N/A")
                raise RuntimeError(f"Unexpected API response format: {result}")

            if not result["choices"] or len(result["choices"]) == 0:
                logger.error("Empty choices in response")
                raise RuntimeError("No transcription choices returned")

            content = result["choices"][0]["message"]["content"]
            logger.info("vLLM response", content_preview=content[:100], content_type=type(content).__name__)

            # Try to extract JSON array from content
            try:
                text_stripped = content.strip()
                logger.info("Stripped content", text_stripped_preview=text_stripped[:200], text_stripped_len=len(text_stripped))
                
                # Remove "assistant" prefix if present
                if text_stripped.startswith("assistant"):
                    text_stripped = text_stripped.split("\n", 1)[-1].strip()
                    logger.info("Removed assistant prefix", text_stripped_preview=text_stripped[:100])
                
                # Look for JSON array pattern
                import re
                json_match = re.search(r'\[.*\]$', text_stripped, re.DOTALL)
                if json_match:
                    json_str = json_match.group(0)
                    logger.info("Found JSON match", json_str_preview=json_str[:100], json_str_len=len(json_str))
                    
                    # Try to parse the JSON
                    try:
                        parsed_content = json.loads(json_str)
                        logger.info("Successfully parsed JSON", parsed_type=type(parsed_content).__name__, parsed_len=len(parsed_content) if isinstance(parsed_content, list) else "N/A")
                        return {"text": parsed_content}
                    except json.JSONDecodeError as e:
                        logger.error("Failed to parse JSON", error=str(e), error_pos=e.pos)
                        # Return raw content as fallback
                        return {"text": content}
                else:
                    logger.warning("No JSON array found in content", preview=text_stripped[:100])
                    return {"text": content}
            except Exception as e:
                logger.error("Error parsing content", error=str(e))
                return {"text": content}


class ConnectionManager:
    """Manage WebSocket connections."""

    def __init__(self):
        self.active_connections: set[WebSocket] = set()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.add(websocket)
        logger.info("Client connected", total_connections=len(self.active_connections))

    def disconnect(self, websocket: WebSocket):
        self.active_connections.discard(websocket)
        logger.info("Client disconnected", total_connections=len(self.active_connections))


connection_manager = ConnectionManager()
asr_service: Optional[ASRService] = None


async def audio_transcription_endpoint(websocket: WebSocket):
    """Handle audio transcription via WebSocket."""
    await websocket.accept()
    connection_manager.disconnect(websocket)
    connection_manager.connect(websocket)
    request_count = 0

    try:
        while True:
            message = await websocket.receive_text()
            request_count += 1
            logger.info("Received message", request_count=request_count, message_len=len(message))
            try:
                data = json.loads(message)

                if data.get("type") == "audio":
                    audio_base64 = data.get("audio", "")
                    if isinstance(audio_base64, str):
                        audio_data = base64.b64decode(audio_base64)
                    else:
                        audio_data = audio_base64

                    sample_rate = data.get("sample_rate", 24000)

                    logger.info("Processing audio", audio_size=len(audio_data))

                    result = await asr_service.transcribe(audio_data, sample_rate)

                    logger.info("Sending to client", result_type=type(result).__name__, result_keys=result.keys() if isinstance(result, dict) else "N/A")

                    await websocket.send_json({
                        "type": "transcription",
                        "data": result,
                    })

                elif data.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})

            except json.JSONDecodeError:
                await websocket.send_json({
                    "type": "error",
                    "message": "Invalid JSON format",
                })
            except Exception as e:
                logger.error("Processing error", error=str(e), error_type=type(e).__name__)
                # Log full traceback for debugging
                import traceback
                logger.error("Full traceback", traceback=traceback.format_exc())
                await websocket.send_json({
                    "type": "error",
                    "message": str(e),
                })

    except WebSocketDisconnect:
        logger.info("Client disconnected")
    except websockets.exceptions.ConnectionClosed:
        logger.info("Connection closed")
    finally:
        connection_manager.disconnect(websocket)


@asynccontextmanager
async def lifespan(app: Starlette):
    global asr_service
    config = load_config()
    logger.info("Starting ASR WebSocket Server", config=config)
    asr_service = create_asr_service(config)
    await asr_service.initialize()
    app.state.config = config
    yield
    logger.info("Shutting down server")
    await asr_service.cleanup()


async def health_check(request):
    """Health check endpoint."""
    config = request.app.state.config
    return JSONResponse({
        "status": "healthy",
        "service": "asr-websocket-server",
        "vllm": {
            "api_base": config.vllm.api_base,
            "model": config.vllm.model,
        },
        "websocket": {
            "host": config.websocket.host,
            "port": config.websocket.port,
        },
    })


app = Starlette(
    lifespan=lifespan,
    routes=[
        WebSocketRoute("/ws", endpoint=audio_transcription_endpoint),
        WebSocketRoute("/health", endpoint=health_check),
    ],
)


def setup_cors(app, config):
    if config.cors.enabled:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=config.cors.allow_origins,
            allow_methods=config.cors.allow_methods,
            allow_headers=config.cors.allow_headers,
        )


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="ASR WebSocket Server")
    parser.add_argument("--config", type=str, help="Path to config.yaml file")
    parser.add_argument("--host", type=str, help="Server host (overrides config)")
    parser.add_argument("--port", type=int, help="Server port (overrides config)")
    parser.add_argument("--api-base", type=str, help="vLLM API base URL (overrides config)")
    parser.add_argument("--model", type=str, help="Model name (overrides config)")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.host:
        config.websocket.host = args.host
    if args.port:
        config.websocket.port = args.port
    if args.api_base:
        config.vllm.api_base = args.api_base
    if args.model:
        config.vllm.model = args.model

    setup_cors(app, config)

    print(f"Starting server on {config.websocket.host}:{config.websocket.port}")
    uvicorn.run(
        app,
        host=config.websocket.host,
        port=config.websocket.port,
        log_level=config.logging.level.lower(),
    )
