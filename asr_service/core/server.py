#!/usr/bin/env python3
"""WebSocket server for connecting to vLLM's OpenAI-compatible API for audio transcription."""

import argparse
import asyncio
import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass, field
from contextlib import asynccontextmanager

import structlog
import uvicorn
import websockets
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect
from starlette.middleware import Middleware

config_path = Path(__file__).resolve().parent.parent.parent
if str(config_path) not in sys.path:
    sys.path.insert(0, str(config_path))
from config import load_config

try:
    from .impl import ASRService, VibeVoiceASRService, Qwen3ASRService, create_asr_service
    from .base import ASRInitializationError, ASRTranscriptionError
except ImportError:
    from ASRService.asr.core.impl import ASRService, VibeVoiceASRService, Qwen3ASRService, create_asr_service
    from ASRService.asr.core.base import ASRInitializationError, ASRTranscriptionError

logger = structlog.get_logger(__name__)


@dataclass
class ConnectionManager:
    """Manage WebSocket connections with enhanced tracking."""
    connections: Dict[str, WebSocket] = field(default_factory=dict)
    connection_info: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    
    def add(self, websocket: WebSocket) -> str:
        """Add a new connection and return connection ID.
        
        Args:
            websocket: The WebSocket connection
            
        Returns:
            Connection ID string
        """
        conn_id = f"{websocket.client.host}:{websocket.client.port}:{int(time.time())}"
        self.connections[conn_id] = websocket
        self.connection_info[conn_id] = {
            "host": websocket.client.host,
            "port": websocket.client.port,
            "connected_at": time.time(),
            "requests": 0,
            "bytes_processed": 0,
        }
        logger.info("Client connected", 
                   conn_id=conn_id, 
                   host=websocket.client.host, 
                   port=websocket.client.port,
                   total_connections=len(self.connections))
        return conn_id
    
    def remove(self, conn_id: str) -> None:
        """Remove a connection.
        
        Args:
            conn_id: Connection ID to remove
        """
        if conn_id in self.connections:
            del self.connections[conn_id]
            del self.connection_info[conn_id]
            logger.info("Client disconnected", 
                       conn_id=conn_id,
                       total_connections=len(self.connections))
    
    def update_stats(self, conn_id: str, bytes_count: int = 0) -> None:
        """Update connection statistics.
        
        Args:
            conn_id: Connection ID
            bytes_count: Number of bytes processed
        """
        if conn_id in self.connection_info:
            self.connection_info[conn_id]["requests"] += 1
            self.connection_info[conn_id]["bytes_processed"] += bytes_count
    
    def get_stats(self, conn_id: str) -> Optional[Dict[str, Any]]:
        """Get connection statistics.
        
        Args:
            conn_id: Connection ID
            
        Returns:
            Connection statistics or None if not found
        """
        return self.connection_info.get(conn_id)
    
    @property
    def count(self) -> int:
        """Get total number of active connections."""
        return len(self.connections)


connection_manager = ConnectionManager()
asr_service: Optional[ASRService] = None


class WebSocketProtocolError(Exception):
    """Exception raised for WebSocket protocol errors."""
    pass


async def audio_transcription_endpoint(websocket: WebSocket):
    """Handle audio transcription via WebSocket."""
    conn_id = None
    try:
        await websocket.accept()
        conn_id = connection_manager.add(websocket)
        
        while True:
            message = await websocket.receive_text()
            
            try:
                data = json.loads(message)
                msg_type = data.get("type", "")
                
                if msg_type == "setup":
                    system_prompt = data.get("system_prompt", None)
                    asr_service.set_system_prompt(system_prompt)
                    logger.info("Session system prompt configured", 
                              conn_id=conn_id,
                              has_prompt=bool(system_prompt))
                    await websocket.send_json({
                        "type": "setup_ack",
                        "system_prompt_configured": bool(system_prompt),
                        "connection_id": conn_id,
                    })

                elif msg_type == "audio":
                    audio_base64 = data.get("audio", "")
                    if isinstance(audio_base64, str):
                        audio_data = base64.b64decode(audio_base64)
                    else:
                        audio_data = audio_base64

                    sample_rate = data.get("sample_rate", 24000)
                    context_info = data.get("context_info", None)
                    
                    audio_size = len(audio_data)
                    logger.info("Processing audio", 
                               conn_id=conn_id,
                               audio_size=audio_size,
                               has_context=bool(context_info))
                    
                    try:
                        result = await asyncio.wait_for(
                            asr_service.transcribe(audio_data, sample_rate, context_info),
                            timeout=30.0
                        )
                        
                        connection_manager.update_stats(conn_id, audio_size)
                        stats = connection_manager.get_stats(conn_id)
                        
                        logger.info("Transcription successful", 
                                   conn_id=conn_id,
                                   result_type=type(result).__name__,
                                   processing_time=stats["requests"] if stats else "N/A")
                        
                        await websocket.send_json({
                            "type": "transcription",
                            "data": result,
                            "stats": {
                                "requests": stats["requests"] if stats else 0,
                                "bytes_processed": stats["bytes_processed"] if stats else 0,
                            }
                        })
                        
                    except asyncio.TimeoutError:
                        logger.error("Transcription timeout", conn_id=conn_id)
                        await websocket.send_json({
                            "type": "error",
                            "message": "Transcription timeout. Please try again.",
                            "error_type": "timeout",
                        })

                elif msg_type == "ping":
                    await websocket.send_json({
                        "type": "pong",
                        "timestamp": time.time(),
                    })

                elif msg_type == "stats":
                    stats = connection_manager.get_stats(conn_id)
                    await websocket.send_json({
                        "type": "stats",
                        "data": {
                            "requests": stats["requests"] if stats else 0,
                            "bytes_processed": stats["bytes_processed"] if stats else 0,
                            "connection_duration": time.time() - stats["connected_at"] if stats else 0,
                        }
                    })

                else:
                    logger.warning("Unknown message type", conn_id=conn_id, msg_type=msg_type)
                    await websocket.send_json({
                        "type": "error",
                        "message": f"Unknown message type: {msg_type}",
                        "error_type": "protocol_error",
                    })

            except json.JSONDecodeError as e:
                logger.error("Invalid JSON", conn_id=conn_id, error=str(e))
                await websocket.send_json({
                    "type": "error",
                    "message": "Invalid JSON format",
                    "error_type": "parse_error",
                })
            except ASRTranscriptionError as e:
                logger.error("Transcription error", 
                           conn_id=conn_id, 
                           error=str(e),
                           error_type=type(e).__name__)
                await websocket.send_json({
                    "type": "error",
                    "message": str(e),
                    "error_type": "transcription_error",
                    "details": e.details if hasattr(e, 'details') else {},
                })
            except Exception as e:
                logger.error("Processing error", 
                           conn_id=conn_id, 
                           error=str(e), 
                           error_type=type(e).__name__)
                import traceback
                logger.error("Full traceback", conn_id=conn_id, traceback=traceback.format_exc())
                await websocket.send_json({
                    "type": "error",
                    "message": str(e),
                    "error_type": "internal_error",
                })

    except WebSocketDisconnect:
        logger.info("Client disconnected", conn_id=conn_id)
    except websockets.exceptions.ConnectionClosed as e:
        logger.info("Connection closed", conn_id=conn_id, reason=str(e))
    except Exception as e:
        logger.error("Unhandled exception", conn_id=conn_id, error=str(e), error_type=type(e).__name__)
        import traceback
        logger.error("Full traceback", conn_id=conn_id, traceback=traceback.format_exc())
    finally:
        if conn_id:
            connection_manager.remove(conn_id)


async def health_check(request):
    """Health check endpoint with detailed status."""
    config = request.app.state.config
    service_status = "healthy"
    service_details = {}
    
    try:
        if asr_service:
            service_details = {
                "service_name": asr_service.get_service_name(),
                "api_base": asr_service.api_base,
                "model": asr_service.model,
                "initialized": getattr(asr_service, '_initialized', False),
            }
    except Exception as e:
        service_status = "degraded"
        service_details["error"] = str(e)
    
    return websockets.JSONResponse({
        "status": service_status,
        "service": "asr-websocket-server",
        "version": "1.0.0",
        "connections": {
            "active": connection_manager.count,
        },
        "vllm": {
            "api_base": config.vllm.api_base,
            "model": config.vllm.model,
        },
        "websocket": {
            "host": config.websocket.host,
            "port": config.websocket.port,
        },
        "details": service_details,
    })


async def lifespan(app: Starlette):
    """Application lifespan manager."""
    global asr_service
    config = None
    
    try:
        config = load_config()
        logger.info("Starting ASR WebSocket Server", config=config)
        asr_service = create_asr_service(config)
        await asr_service.initialize()
        app.state.config = config
        logger.info("ASR WebSocket Server started successfully")
        yield
    except ASRInitializationError as e:
        logger.error("Failed to initialize ASR service", error=str(e))
        raise
    except Exception as e:
        logger.error("Failed to start server", error=str(e))
        raise
    finally:
        logger.info("Shutting down server")
        if asr_service:
            await asr_service.cleanup()
        logger.info("Server shutdown complete")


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


def main(config_path: str = None):
    """Main entry point for the ASR WebSocket server.
    
    Args:
        config_path: Path to config.yaml file. If None, uses default config path.
    """
    parser = argparse.ArgumentParser(description="ASR WebSocket Server")
    parser.add_argument("--config", type=str, default=config_path, help="Path to config.yaml file")
    parser.add_argument("--host", type=str, help="Server host (overrides config)")
    parser.add_argument("--port", type=int, help="Server port (overrides config)")
    parser.add_argument("--api-base", type=str, help="vLLM API base URL (overrides config)")
    parser.add_argument("--model", type=str, help="Model name (overrides config)")
    args = parser.parse_args()

    if args.config:
        config = load_config(args.config)
    else:
        config = load_config()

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
    print(f"vLLM API: {config.vllm.api_base}")
    print(f"Model: {config.vllm.model}")
    
    uvicorn.run(
        app,
        host=config.websocket.host,
        port=config.websocket.port,
        log_level=config.logging.level.lower(),
    )


if __name__ == "__main__":
    main()
