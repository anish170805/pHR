"""LiveKit agent worker. Run: python -m app.voice.worker dev  (from backend/)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os

# The forkserver preload by default loads the ~450 MB local end-of-turn model.
# That OOM-kills / stalls the 512 MB Render free instance; we use LiveKit's
# cloud turn detector instead, so skip the local model preload.
os.environ.setdefault("LIVEKIT_AGENTS_PRELOAD_LOCAL_INFERENCE", "0")

from aiohttp import web

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    FlushSentinel,
    JobContext,
    ModelSettings,
    TurnHandlingOptions,
    cli,
    inference,
    llm,
    room_io,
)
from livekit.agents.utils import http_server as _livekit_http_server
from livekit.agents.worker import ServerEnvOption

from app.voice.backend_client import BackendClient, BackendError
from app.voice.settings import get_worker_settings, load_env
from app.voice.transcript import normalize_transcript
from langgraph_agent.greetings import WELCOME

logger = logging.getLogger("phr.voice")
DATA_TOPIC = "phr.voice"
FILLER = "Let me check that. "
ERROR_SPEECH = {
    "UNAUTHENTICATED": "Your session has expired. Please sign in again.",
    "NOT_FOUND": "This voice session is no longer valid. Please start a new one.",
    "RATE_LIMITED": "Please wait a moment, then try again.",
    "VALIDATION_ERROR": "I couldn't process that. Please say it more briefly.",
}
DEFAULT_ERROR_SPEECH = "Sorry, I couldn't complete that just now. Please try again."


class _BackendLLM(llm.LLM):
    """Placeholder so AgentSession runs llm_node. Never called."""

    def chat(self, **kwargs):
        raise RuntimeError("llm_node must be overridden")


def latest_user_text(chat_ctx: llm.ChatContext) -> str:
    for item in reversed(chat_ctx.items):
        if item.type == "message" and item.role == "user":
            return (item.text_content or "").strip()
    return ""


class PhrVoiceAgent(Agent):
    def __init__(self, *, backend, session_id, room, identity, filler_delay):
        super().__init__(instructions="")  # prompts live in LangGraph
        self._backend = backend
        self._session_id = session_id
        self._room = room
        self._identity = identity
        self._filler_delay = filler_delay

    async def _publish(self, payload: dict) -> None:
        try:
            await self._room.local_participant.publish_data(
                json.dumps(payload).encode(),
                reliable=True,
                topic=DATA_TOPIC,
                destination_identities=[self._identity],
            )
        except Exception as exc:  # noqa: BLE001 - UI extras must not stop speech
            logger.warning("Data publish failed type=%s", type(exc).__name__)

    async def greet(self) -> None:
        """Speak first, and show the same words on screen."""
        await self._publish({"type": "answer", "answer": WELCOME, "citations": [], "partial": False})
        self.session.say(WELCOME)

    async def llm_node(self, chat_ctx, tools, model_settings: ModelSettings):
        # Only the newest user text is sent. History is owned by the backend.
        transcript = normalize_transcript(latest_user_text(chat_ctx))
        if not transcript:
            return

        stream = self._backend.invoke(
            {
                "session_id": self._session_id,
                "room": self._room.name,
                "participant_identity": self._identity,
                "transcript": transcript,
            }
        )
        loop = asyncio.get_running_loop()
        filler_at = loop.time() + self._filler_delay
        filler_sent = False
        pending = asyncio.ensure_future(anext(stream))
        try:
            while True:
                wait = None if filler_sent else max(0.0, filler_at - loop.time())
                done, _ = await asyncio.wait({pending}, timeout=wait)
                if not done:
                    filler_sent = True
                    yield FILLER
                    yield FlushSentinel()
                    continue
                try:
                    event, data = pending.result()
                except StopAsyncIteration:
                    raise BackendError("INTERNAL") from None
                if event == "final":
                    await self._publish({"type": "answer", **data})  # screen
                    yield data["spoken_text"]  # voice, full answer
                    return
                if event == "status":
                    await self._publish({"type": "status", "stage": data["stage"]})
                elif event == "tool":
                    await self._publish({"type": "tool", **data})
                pending = asyncio.ensure_future(anext(stream))
        except BackendError as exc:
            logger.warning("Agent turn failed code=%s", exc.code)
            await self._publish({"type": "error", "code": exc.code})
            yield ERROR_SPEECH.get(exc.code, DEFAULT_ERROR_SPEECH)
        finally:
            # Also runs on user interruption.
            if not pending.done():
                pending.cancel()
                with contextlib.suppress(asyncio.CancelledError, BackendError):
                    await pending
            await stream.aclose()


def _worker_http_port() -> ServerEnvOption[int]:
    """Bind the worker's HTTP health server to Render's $PORT when present.

    On Render Web Services, exposing a second port (the 8081 production
    default) makes Render detect an unexpected open port and restart the
    instance. Local `dev` mode keeps the ephemeral default port.
    """
    raw = os.getenv("PORT", "").strip()
    prod_port = 8081
    if raw:
        try:
            prod_port = int(raw)
        except ValueError:
            raise ValueError(f"PORT must be an integer, got {raw!r}") from None
        if not 1 <= prod_port <= 65535:
            raise ValueError(f"PORT must be between 1 and 65535, got {prod_port}")
    return ServerEnvOption(dev_default=0, prod_default=prod_port)


_OriginalHttpServer = _livekit_http_server.HttpServer


class _HealthAliasHttpServer(_OriginalHttpServer):
    """LiveKit HTTP server with a permanent /health liveness route.

    Render web services are often configured with Health Check Path /health.
    LiveKit only serves / and /worker, and its / returns 503 until the worker
    finishes prewarming and registers with LiveKit, which can make Render
    restart the instance in a loop.
    """

    def __init__(self, host: str, port: int) -> None:
        super().__init__(host, port)

        async def health(_: web.Request) -> web.Response:
            return web.Response(text="OK")

        self.app.router.add_get("/health", health)


_livekit_http_server.HttpServer = _HealthAliasHttpServer


load_env()
settings = get_worker_settings()
server = AgentServer(
    host="0.0.0.0",
    port=_worker_http_port(),
    # On Render's free 0.1 CPU instance the default 0.7 threshold marks the
    # worker "at full capacity" during startup, so let it accept one call.
    load_threshold=ServerEnvOption(dev_default=math.inf, prod_default=1.0),
    num_idle_processes=ServerEnvOption(dev_default=0, prod_default=1),
    initialize_process_timeout=30.0,
)
# Answer Render's / health check while the idle process is still prewarming.
# LiveKit only uses this sentinel before registration; the real worker id is
# set once it connects. livekit-agents is pinned to 1.9.0.
server._id = "starting"


@server.rtc_session(agent_name=settings.agent_name)
async def entrypoint(ctx: JobContext) -> None:
    try:
        session_id = json.loads(ctx.job.metadata or "{}")["session_id"]
    except (ValueError, KeyError, TypeError):
        logger.error("Job without session_id")
        ctx.shutdown()
        return

    await ctx.connect()
    participant = await ctx.wait_for_participant()

    backend = BackendClient(
        settings.backend_url,
        settings.internal_token,
        settings.request_timeout_seconds,
    )
    ctx.add_shutdown_callback(backend.aclose)

    session = AgentSession(
        vad=inference.VAD(),
        stt=inference.STT(settings.stt_model, language=settings.stt_language),
        llm=_BackendLLM(),
        tts=inference.TTS(settings.tts_model, voice=settings.tts_voice),
        turn_handling=TurnHandlingOptions(
            # "v1" uses the LiveKit cloud turn detector; the default "v1-mini"
            # loads a ~450 MB local model that does not fit Render's 512 MB.
            turn_detection=inference.TurnDetector(version="v1", local_fallback=False),
            preemptive_generation={"enabled": False},
        ),
    )
    agent = PhrVoiceAgent(
        backend=backend,
        session_id=session_id,
        room=ctx.room,
        identity=participant.identity,
        filler_delay=settings.filler_delay_seconds,
    )
    await session.start(
        room=ctx.room,
        agent=agent,
        room_options=room_io.RoomOptions(
            text_input=False,
            participant_identity=participant.identity,
        ),
        record=False,  # no audio/transcript upload
    )
    await agent.greet()


if __name__ == "__main__":
    cli.run_app(server)
