#!/usr/bin/env python3
"""ASR WebSocket Client.

Send audio to WebSocket server for transcription. Supports:
- Session context with system prompts
- Hotwords from config for improved accuracy
- Per-request context overrides
"""

import argparse
import asyncio
import base64
import json
import os
import sys
from pathlib import Path
from typing import Optional

import structlog
import websockets

config_path = Path(__file__).resolve().parent.parent.parent
if str(config_path) not in sys.path:
    sys.path.insert(0, str(config_path))
from config import load_config

logger = structlog.get_logger(__name__)


def load_hotwords_from_config(config_path: str = None) -> str:
    """从配置文件加载热词。

Returns:
        逗号分隔的热词字符串，如果禁用或未找到则返回空字符串
    """
    config = load_config(config_path)
    hotwords_config = config.hotwords

    if not hotwords_config.enabled:
        return ""

    words = hotwords_config.words

    if isinstance(words, list):
        words = ", ".join(words)

    return words.strip()


def load_system_prompt_from_config(config_path: str = None) -> str:
    """从配置文件加载系统提示词。

Returns:
        系统提示词字符串，如果禁用或未找到则返回空字符串
    """
    config = load_config(config_path)
    prompt_config = config.system_prompt

    if not prompt_config.enabled:
        return ""

    return prompt_config.content.strip()


def format_hotwords_for_context(hotwords: str, custom_context: str = None) -> str:
    """将热词和上下文格式化为context_info字符串。

Args:
        hotwords: 来自配置的热词（如"hypertension, diabetes"）
        custom_context: 用户提供的额外上下文

Returns:
        格式化后的上下文字符串
    """
    parts = []

    if hotwords:
        parts.append(f"Hotwords: {hotwords}")

    if custom_context:
        parts.append(custom_context)

    if not parts:
        return None

    return " | ".join(parts)


def load_websocket_uri(config_path: str = None) -> str:
    """Load WebSocket URI from configuration file."""
    if config_path is None:
        config_path = os.environ.get(
            "CONFIG_PATH",
            str(Path(__file__).parent.parent.parent / "config" / "config.yaml")
        )

    config = load_config(config_path)

    host = config.websocket.host
    port = config.websocket.port
    return f"ws://{host}:{port}/ws"


class ASRClient:
    """ASR服务的WebSocket客户端。"""

    def __init__(self, uri: str = None, config_path: str = None):
        if uri is None:
            uri = load_websocket_uri(config_path)
        self.uri = uri
        self.websocket = None
        self.hotwords = load_hotwords_from_config(config_path)
        self.system_prompt = load_system_prompt_from_config(config_path)

        if self.hotwords:
            logger.info("Hotwords loaded from config", hotwords=self.hotwords)
        if self.system_prompt:
            logger.info("System prompt loaded from config", role=self.system_prompt[:100])

    async def connect(self, auto_setup: bool = True):
        """连接到WebSocket服务器。

Args:
            auto_setup: 如果为True，连接时自动应用配置文件中的system_prompt
        """
        self.websocket = await websockets.connect(self.uri)
        logger.info("Connected to server", uri=self.uri)

        if auto_setup and self.system_prompt:
            await self.setup(self.system_prompt)

    async def close(self):
        """关闭连接。"""
        if self.websocket:
            await self.websocket.close()
            self.websocket = None
            logger.info("Disconnected from server")

    async def setup(self, system_prompt: str = None) -> dict:
        """配置会话设置（如系统提示词上下文）。

Args:
            system_prompt: 系统提示词或转写上下文信息
                          示例：
                          - 医学："Medical terms: hypertension, diabetes, ECG"
                          - 银行："Banking terms: KYC, AML, SWIFT"
                          - 技术："Tech terms: API, Kubernetes, Docker"

Returns:
            服务器确认
        """
        if not self.websocket:
            raise RuntimeError("Not connected to server")

        message = {
            "type": "setup",
        }

        if system_prompt:
            message["system_prompt"] = system_prompt

        logger.info("Sending setup message", has_prompt=bool(system_prompt))

        await self.websocket.send(json.dumps(message))

        response = await self.websocket.recv()
        result = json.loads(response)
        logger.info("Setup response", result=result)
        return result

    async def send_audio(
        self,
        audio_path: str,
        sample_rate: int = 24000,
        context_info: str = None,
        use_hotwords: bool = True,
    ) -> dict:
        """发送音频文件进行转写。

Args:
            audio_path: 音频文件路径
            sample_rate: 音频采样率
            context_info: 此请求的额外上下文信息
            use_hotwords: 是否自动附加配置文件中的热词（默认：True）

Returns:
            转写结果
        """
        if not self.websocket:
            raise RuntimeError("Not connected to server")

        audio_path = Path(audio_path)
        audio_data = audio_path.read_bytes()

        audio_base64 = base64.b64encode(audio_data).decode("utf-8")

        message = {
            "type": "audio",
            "audio": audio_base64,
            "sample_rate": sample_rate,
            "filename": audio_path.name,
        }

        final_context = None
        if use_hotwords and self.hotwords:
            final_context = format_hotwords_for_context(self.hotwords, context_info)
        elif context_info:
            final_context = context_info

        if final_context:
            message["context_info"] = final_context

        logger.info("Sending audio", file=audio_path.name, size=len(audio_data),
                    has_hotwords=use_hotwords and bool(self.hotwords),
                    has_context=bool(final_context))

        await self.websocket.send(json.dumps(message))

        response = await self.websocket.recv()
        logger.info("Received response", response_type=type(response).__name__, response_len=len(response))
        result = json.loads(response)
        logger.info("Parsed result", result_type=type(result).__name__, keys=result.keys() if isinstance(result, dict) else "N/A")

        if result.get("type") == "transcription":
            data = result.get("data", {})
            logger.info("Data content", data_type=type(data).__name__, data_keys=data.keys() if isinstance(data, dict) else "N/A")

            if isinstance(data, dict) and "text" in data:
                text_content = data["text"]
                logger.info("Text content raw", text_preview=str(text_content)[:200] if text_content else "EMPTY", text_type=type(text_content).__name__)

                if isinstance(text_content, (list, dict)):
                    logger.info("Text content already parsed", parsed=True)
                elif isinstance(text_content, str):
                    logger.warning("Text content is string, server should have parsed it", preview=text_content[:100])
                else:
                    logger.warning("Unknown text content type", type=type(text_content).__name__)

            return data
        elif result.get("type") == "error":
            raise RuntimeError(result.get("message", "Unknown error"))
        else:
            raise RuntimeError(f"Unexpected response type: {result.get('type')}")

    async def stream_audio(self, audio_chunks: list) -> list:
        """流式转写多个音频块。

Args:
            audio_chunks: 音频数据块列表

Returns:
            转写结果列表
        """
        results = []
        for i, chunk in enumerate(audio_chunks):
            logger.info(f"Sending chunk {i + 1}/{len(audio_chunks)}")
            try:
                result = await self.send_audio(chunk)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing chunk {i + 1}", error=str(e))
                results.append({"error": str(e)})
        return results


async def main():
    """演示：发送音频文件到服务器。"""
    parser = argparse.ArgumentParser(description="ASR WebSocket Client Demo")
    parser.add_argument("--config", type=str, help="Path to config.yaml file")
    parser.add_argument("--uri", type=str, help="WebSocket server URI (overrides config)")
    parser.add_argument("--audio", type=str, required=True, help="Audio file to transcribe")
    parser.add_argument("--system-prompt", type=str, default=None,
                        help="System prompt for context (overrides config)")
    parser.add_argument("--context-info", type=str, default=None,
                        help="Context info for single request (additional context)")
    parser.add_argument("--hotwords", type=str, default=None,
                        help="Override hotwords from config (comma-separated)")
    parser.add_argument("--no-hotwords", action="store_true",
                        help="Disable hotwords from config")
    parser.add_argument("--no-auto-setup", action="store_true",
                        help="Disable automatic system_prompt from config on connect")
    args = parser.parse_args()

    if args.uri:
        uri = args.uri
    else:
        uri = load_websocket_uri(args.config)

    logger.info("Using WebSocket URI", uri=uri)
    client = ASRClient(uri=uri, config_path=args.config)

    if args.hotwords:
        client.hotwords = args.hotwords
        logger.info("Hotwords overridden from CLI", hotwords=args.hotwords)
    elif args.no_hotwords:
        client.hotwords = ""
        logger.info("Hotwords disabled")

    if args.system_prompt:
        client.system_prompt = args.system_prompt
        logger.info("System prompt overridden from CLI", role=args.system_prompt[:100])

    try:
        await client.connect(auto_setup=not args.no_auto_setup)

        if args.system_prompt:
            print(f"\n=== Setting System Prompt ===")
            print(f"Context: {args.system_prompt}")
            await client.setup(args.system_prompt)

        use_hotwords = not args.no_hotwords and bool(client.hotwords)
        result = await client.send_audio(args.audio, context_info=args.context_info,
                                         use_hotwords=use_hotwords)

        print("\n=== Transcription Result ===")
        print(json.dumps(result, indent=2, ensure_ascii=False))

    except Exception as e:
        print(f"Error: {e}")
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())


def entry_point():
    """Synchronous entry point for CLI script."""
    asyncio.run(main())
