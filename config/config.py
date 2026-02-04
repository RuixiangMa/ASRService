"""Configuration management for ASR WebSocket service."""

import os
from pathlib import Path
from typing import Optional, List
from dataclasses import dataclass, field

import yaml
import structlog

logger = structlog.get_logger(__name__)


@dataclass
class VLLMConfig:
    """Configuration for vLLM server connection."""
    api_base: str = "http://localhost:8000/v1"
    model: str = "microsoft/VibeVoice-ASR"
    api_key: Optional[str] = None

    def __post_init__(self):
        if not self.api_base:
            raise ValueError("vLLM API base URL cannot be empty")
        if not self.model:
            raise ValueError("Model name cannot be empty")
        if self.api_base.endswith("/"):
            self.api_base = self.api_base.rstrip("/")


@dataclass
class WebSocketConfig:
    """Configuration for WebSocket server."""
    host: str = "0.0.0.0"
    port: int = 8001
    ping_interval: int = 30
    ping_timeout: int = 10

    def __post_init__(self):
        if not isinstance(self.port, int) or not (0 < self.port <= 65535):
            raise ValueError(f"Invalid port number: {self.port}. Must be between 1 and 65535.")
        if self.ping_interval < 0:
            raise ValueError(f"ping_interval must be non-negative, got {self.ping_interval}")
        if self.ping_timeout < 0:
            raise ValueError(f"ping_timeout must be non-negative, got {self.ping_timeout}")


@dataclass
class ASRConfig:
    """Configuration for ASR service parameters."""
    max_tokens: int = 256
    temperature: float = 0.0
    language: Optional[str] = None
    prompt: Optional[str] = None

    def __post_init__(self):
        if not isinstance(self.max_tokens, int) or self.max_tokens < 1:
            raise ValueError(f"max_tokens must be a positive integer, got {self.max_tokens}")
        if not isinstance(self.temperature, (int, float)) or not (0.0 <= self.temperature <= 2.0):
            raise ValueError(f"temperature must be between 0.0 and 2.0, got {self.temperature}")


@dataclass
class AudioConfig:
    """Configuration for audio processing."""
    sample_rate: int = 24000
    format: str = "wav"
    max_duration: int = 600

    def __post_init__(self):
        if not isinstance(self.sample_rate, int) or self.sample_rate < 1:
            raise ValueError(f"sample_rate must be a positive integer, got {self.sample_rate}")
        if self.format not in ["wav", "mp3", "ogg", "flac"]:
            raise ValueError(f"Unsupported audio format: {self.format}. Supported formats: wav, mp3, ogg, flac")
        if not isinstance(self.max_duration, int) or self.max_duration < 1:
            raise ValueError(f"max_duration must be a positive integer, got {self.max_duration}")


@dataclass
class LoggingConfig:
    """Configuration for logging."""
    level: str = "INFO"
    format: str = "json"

    def __post_init__(self):
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if self.level.upper() not in valid_levels:
            raise ValueError(f"Invalid log level: {self.level}. Must be one of {valid_levels}")
        if self.format not in ["json", "console", "pretty"]:
            raise ValueError(f"Invalid log format: {self.format}. Must be one of: json, console, pretty")


@dataclass
class CORSConfig:
    """Configuration for CORS middleware."""
    enabled: bool = True
    allow_origins: List[str] = field(default_factory=lambda: ["*"])
    allow_methods: List[str] = field(default_factory=lambda: ["*"])
    allow_headers: List[str] = field(default_factory=lambda: ["*"])

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError(f"enabled must be a boolean, got {type(self.enabled)}")


@dataclass
class HotwordsConfig:
    """Configuration for hotwords."""
    enabled: bool = False
    words: str = ""

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError(f"enabled must be a boolean, got {type(self.enabled)}")


@dataclass
class SystemPromptConfig:
    """Configuration for system prompt."""
    enabled: bool = False
    content: str = ""

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError(f"enabled must be a boolean, got {type(self.enabled)}")


@dataclass
class Config:
    """Main configuration class that combines all config sections."""
    vllm: VLLMConfig = field(default_factory=VLLMConfig)
    websocket: WebSocketConfig = field(default_factory=WebSocketConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    cors: CORSConfig = field(default_factory=CORSConfig)
    hotwords: HotwordsConfig = field(default_factory=HotwordsConfig)
    system_prompt: SystemPromptConfig = field(default_factory=SystemPromptConfig)


def load_config(config_path: str = None) -> Config:
    """Load configuration from YAML file.

    Args:
        config_path: Path to config.yaml file. If None, looks in config/config.yaml.

    Returns:
        Config object with all settings.
    """
    if config_path is None:
        config_path = os.environ.get("CONFIG_PATH", str(Path(__file__).parent / "config.yaml"))

    logger.info("Loading configuration", config_path=config_path)

    if not Path(config_path).exists():
        logger.warning("Config file not found, using defaults", config_path=config_path)
        return create_default_config()

    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f) or {}

    vllm_data = raw_config.get("vllm", {})
    vllm = VLLMConfig(
        api_base=vllm_data.get("api_base", "http://localhost:8000/v1"),
        model=vllm_data.get("model", "microsoft/VibeVoice-ASR"),
        api_key=vllm_data.get("api_key"),
    )

    ws_data = raw_config.get("websocket", {})
    websocket = WebSocketConfig(
        host=ws_data.get("host", "0.0.0.0"),
        port=ws_data.get("port", 8001),
        ping_interval=ws_data.get("ping_interval", 30),
        ping_timeout=ws_data.get("ping_timeout", 10),
    )

    asr_data = raw_config.get("asr", {})
    asr = ASRConfig(
        max_tokens=asr_data.get("max_tokens", 256),
        temperature=asr_data.get("temperature", 0.0),
        language=asr_data.get("language"),
        prompt=asr_data.get("prompt"),
    )

    audio_data = raw_config.get("audio", {})
    audio = AudioConfig(
        sample_rate=audio_data.get("sample_rate", 24000),
        format=audio_data.get("format", "wav"),
        max_duration=audio_data.get("max_duration", 600),
    )

    logging_data = raw_config.get("logging", {})
    logging_config = LoggingConfig(
        level=logging_data.get("level", "INFO"),
        format=logging_data.get("format", "json"),
    )

    cors_data = raw_config.get("cors", {})
    cors = CORSConfig(
        enabled=cors_data.get("enabled", True),
        allow_origins=cors_data.get("allow_origins") if cors_data.get("allow_origins") else ["*"],
        allow_methods=cors_data.get("allow_methods") if cors_data.get("allow_methods") else ["*"],
        allow_headers=cors_data.get("allow_headers") if cors_data.get("allow_headers") else ["*"],
    )

    hotwords_data = raw_config.get("hotwords", {})
    hotwords = HotwordsConfig(
        enabled=hotwords_data.get("enabled", False),
        words=hotwords_data.get("words", ""),
    )

    prompt_data = raw_config.get("system_prompt", {})
    system_prompt = SystemPromptConfig(
        enabled=prompt_data.get("enabled", False),
        content=prompt_data.get("content", ""),
    )

    config = Config(
        vllm=vllm,
        websocket=websocket,
        asr=asr,
        audio=audio,
        logging=logging_config,
        cors=cors,
        hotwords=hotwords,
        system_prompt=system_prompt,
    )

    logger.info("Configuration loaded successfully")
    return config


def create_default_config() -> Config:
    """Create a default configuration."""
    return Config(
        vllm=VLLMConfig(api_base="http://localhost:8000/v1", model="microsoft/VibeVoice-ASR"),
        websocket=WebSocketConfig(host="0.0.0.0", port=8001),
        asr=ASRConfig(),
        audio=AudioConfig(),
        logging=LoggingConfig(),
        cors=CORSConfig(),
        hotwords=HotwordsConfig(),
        system_prompt=SystemPromptConfig(),
    )
