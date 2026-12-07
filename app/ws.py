import json
import os
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.agent import EndOfThought
from app.pipeline import append_delta, maybe_emit
from app.schemas import DeltaIn
from app.session_store import get_or_create_session


router = APIRouter()

DETECTOR = EndOfThought(pause_ms=900, stable_n=2, min_words=10, max_words=60)
USE_STREAMING_COACH = os.getenv("USE_STREAMING_COACH", "false").lower() in ("1", "true", "yes")


def _latency_ms(latency: dict, start_key: str, end_key: str):
    start = latency.get(start_key)
    end = latency.get(end_key)
    if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
        return None
    return round(max(0.0, end - start) * 1000.0, 2)


def _finalize_latency(latency: dict | None) -> dict:
    out = dict(latency or {})
    out["backend_sent_at"] = time.time()
    out["backend_total_ms"] = _latency_ms(out, "backend_received_at", "backend_sent_at")
    out["interpreter_ms"] = _latency_ms(out, "interpreter_start_at", "interpreter_end_at")
    out["router_ms"] = _latency_ms(out, "router_start_at", "router_end_at")
    out["retrieval_ms"] = _latency_ms(out, "retrieval_start_at", "retrieval_end_at")
    out["llm_ms"] = _latency_ms(out, "llm_start_at", "llm_end_at")
    out["end_to_end_estimate_ms"] = _latency_ms(out, "frontend_sent_at", "backend_sent_at")
    return out


def _coach_stream_text(out: dict) -> str:
    coach_final = out.get("coach_final") if isinstance(out, dict) else None
    if not isinstance(coach_final, dict):
        return ""

    parts = []
    for idx, suggestion in enumerate(coach_final.get("suggestions") or [], start=1):
        if suggestion:
            parts.append(f"{idx}. {suggestion}")
    follow_up = coach_final.get("follow_up")
    if follow_up:
        parts.append(f"Follow-up: {follow_up}")
    bridge = coach_final.get("bridge")
    if bridge:
        parts.append(f"Bridge: {bridge}")
    return "\n".join(parts).strip()


def _chunk_stream_text(text: str, chunk_size: int = 80):
    text = text or ""
    for i in range(0, len(text), chunk_size):
        chunk = text[i:i + chunk_size]
        if chunk:
            yield chunk


def _should_stream_coach(out: dict) -> bool:
    return (
        USE_STREAMING_COACH
        and isinstance(out, dict)
        and out.get("kind") == "final"
        and out.get("response_type") == "coach_final"
    )


async def _send_coach_stream(ws: WebSocket, *, session_id: str, out: dict) -> None:
    if not _should_stream_coach(out):
        return
    for text_delta in _chunk_stream_text(_coach_stream_text(out)):
        await ws.send_json({
            "emit": True,
            "kind": "answer_delta",
            "data": {
                "text_delta": text_delta,
                "session_id": session_id,
                "response_type": "coach_stream",
            },
        })


@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    if ws.url.hostname not in {"localhost", "127.0.0.1", "::1", "testserver"}:
        await ws.close(code=1008)
        return
    origin = ws.headers.get("origin")
    expected = ("https" if ws.url.scheme == "wss" else "http") + "://" + ws.url.netloc
    if origin and origin != expected:
        await ws.close(code=1008)
        return
    await ws.accept()
    print("[ws] connection accepted", flush=True)

    try:
        while True:
            raw = await ws.receive_text()
            backend_received_at = time.time()
            try:
                payload = json.loads(raw)
                data = DeltaIn(**payload)
                if data.mode not in (None, "append", "replace"):
                    raise ValueError("Invalid transcript mode")
                if data.text is not None and data.text_delta is not None and data.text != data.text_delta:
                    raise ValueError("Conflicting transcript fields")
                if len(data.text or data.text_delta or "") > 16000:
                    raise ValueError("Transcript too large")

                state = get_or_create_session(data.session_id)
                if data.event_id and data.event_id in state.completed_event_ids:
                    await ws.send_json({"emit": False, "kind": "none", "reason": "duplicate_event"})
                    continue
                async def send_result(res):
                    out = dict(res.data or {})
                    out["session_id"] = data.session_id
                    out["latency"] = _finalize_latency(out.get("latency"))
                    out["created_at"] = state.created_at
                    out["last_seen_at"] = state.last_seen_at
                    if isinstance(out.get("usage"), dict):
                        out["usage"]["created_at"] = out["created_at"]
                        out["usage"]["last_seen_at"] = out["last_seen_at"]
                    await _send_coach_stream(ws, session_id=data.session_id, out=out)
                    await ws.send_json({"emit": True, "kind": res.kind, "data": out, "reason": res.reason})

                speaker = data.speaker
                if speaker and state.buffer_text.strip() and state.buffer_speaker != speaker:
                    previous = maybe_emit(state, final=True, detector=DETECTOR)
                    if previous.emit:
                        await send_result(previous)
                state.current_latency = {
                    "frontend_sent_at": data.client_sent_at,
                    "backend_received_at": backend_received_at,
                }
                state.last_audio_source = data.audio_source
                state.last_speaker_mode = data.speaker_mode
                state.last_seen_at = time.time()
                if speaker:
                    state.roles.setdefault(speaker, speaker)
                if data.session_mode in ("coach", "notes"):
                    state.mode = data.session_mode
                if (data.mode or "append") == "replace":
                    replacement = data.text if data.text is not None else data.text_delta
                    if replacement is not None and (replacement.strip() or not data.final):
                        state.buffer_text = replacement.strip()
                    if speaker:
                        state.buffer_speaker = speaker
                    state.last_token_ts = data.ts if data.ts is not None else time.time()
                else:
                    delta = data.text_delta if data.text_delta is not None else (data.text or "")
                    append_delta(state, delta, ts=data.ts, speaker=speaker)
                res = maybe_emit(state, final=bool(data.final), detector=DETECTOR)
                if data.event_id:
                    state.completed_event_ids.append(data.event_id)
                    del state.completed_event_ids[:-512]
                if res.emit:
                    await send_result(res)
                else:
                    await ws.send_json(
                        {
                            "emit": False,
                            "kind": res.kind,
                            "reason": res.reason,
                        }
                    )

            except Exception as e:
                print(f"[ws] error: {type(e).__name__}", flush=True)
                await ws.send_json({"error": "Transcript processing failed; retry or check provider configuration."})

    except WebSocketDisconnect:
        print("[ws] connection closed", flush=True)
