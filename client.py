#!/usr/bin/env python3
"""
ASR WebSocket Client Example

A simple client that sends audio to the WebSocket server for transcription.
"""

import asyncio
import json
import base64
import argparse
import os
import re
from pathlib import Path

import websockets
import structlog
import yaml

logger = structlog.get_logger(__name__)


def load_websocket_uri(config_path: str = None) -> str:
    """Load WebSocket URI from config file."""
    if config_path is None:
        config_path = os.environ.get(
            "CONFIG_PATH",
            Path(__file__).parent / "config.yaml"
        )
    
    if config_path and Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        
        ws_config = config.get("websocket", {})
        host = ws_config.get("host", "localhost")
        port = ws_config.get("port", 8001)
        return f"ws://localhost:{port}/ws"
    
    return "ws://localhost:8001/ws"


class ASRClient:
    """WebSocket client for ASR service."""

    def __init__(self, uri: str = None):
        if uri is None:
            uri = load_websocket_uri()
        self.uri = uri
        self.websocket = None

    async def connect(self):
        """Connect to the WebSocket server."""
        self.websocket = await websockets.connect(self.uri)
        logger.info("Connected to server", uri=self.uri)

    async def close(self):
        """Close the connection."""
        if self.websocket:
            await self.websocket.close()
            self.websocket = None
            logger.info("Disconnected from server")

    async def send_audio(self, audio_path: str, sample_rate: int = 24000) -> dict:
        """
        Send audio file for transcription.

        Args:
            audio_path: Path to audio file
            sample_rate: Audio sample rate

        Returns:
            Transcription result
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

        logger.info("Sending audio", file=audio_path.name, size=len(audio_data))

        await self.websocket.send(json.dumps(message))

        response = await self.websocket.recv()
        logger.info("Received response", response_type=type(response).__name__, response_len=len(response))
        result = json.loads(response)
        logger.info("Parsed result", result_type=type(result).__name__, keys=result.keys() if isinstance(result, dict) else "N/A")
        
        if result.get("type") == "transcription":
            data = result.get("data", {})
            logger.info("Data content", data_type=type(data).__name__, data_keys=data.keys() if isinstance(data, dict) else "N/A")
            
            # Parse text field if it's a JSON string
            if isinstance(data, dict) and "text" in data:
                text_content = data["text"]
                logger.info("Text content raw", text_preview=str(text_content)[:200] if text_content else "EMPTY", text_type=type(text_content).__name__)
                
                # If text is already a list/dict (parsed by server), use as-is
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
        """
        Stream multiple audio chunks for transcription.

        Args:
            audio_chunks: List of audio data chunks

        Returns:
            List of transcription results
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
    """Demo: Send audio file to server."""
    parser = argparse.ArgumentParser(description="ASR WebSocket Client Demo")
    parser.add_argument("--config", type=str, help="Path to config.yaml file")
    parser.add_argument("--uri", type=str, help="WebSocket server URI (overrides config)")
    parser.add_argument("--audio", type=str, required=True, help="Audio file to transcribe")
    args = parser.parse_args()

    if args.uri:
        uri = args.uri
    else:
        uri = load_websocket_uri(args.config)

    logger.info("Using WebSocket URI", uri=uri)
    client = ASRClient(uri=uri)

    try:
        await client.connect()

        result = await client.send_audio(args.audio)
        
        print("\n=== Transcription Result ===")
        print(json.dumps(result, indent=2, ensure_ascii=False))

    except Exception as e:
        print(f"Error: {e}")
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
