"""Tests for mode switching, speculative vs final, notes, and speaker-change flush."""
from starlette.testclient import TestClient
from app.server import app
import app.agent as agent
from app.pipeline import append_delta, maybe_emit
from app.agent import AgentState, EndOfThought


def test_mode_switch_via_ws(monkeypatch):
    def fake_route_question(text: str, **kwargs):
        return {"route": "behavioral_story", "intent": "behavioral", "confidence": 0.9, "rationale": ""}

    def fake_retrieve(query: str, k: int = 4, **kwargs):
        return [{"id": "f", "text": "x", "score": 0.9, "meta": {}}]

    def fake_draft_background(route, text, ctx, prefs, *, state=None):
        return {
            "options": ["stub one", "stub two"],
            "follow_up": "More detail?",
            "bridge": "Tie to role.",
            "ctx_ids": [c["id"] for c in ctx],
        }

    monkeypatch.setattr(agent, "route_question", fake_route_question, raising=True)
    monkeypatch.setattr(agent, "retrieve_context", fake_retrieve, raising=True)
    monkeypatch.setattr(agent, "_draft_background_answer", fake_draft_background, raising=True)

    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        # Set notes mode
        ws.send_json({
            "session_id": "mode_test",
            "session_mode": "notes",
            "text_delta": "We decided to ship next week.",
            "final": True,
        })
        msg = ws.receive_json()
        assert msg.get("emit") is True
        data = msg.get("data", {})
        assert data.get("response_type") == "notes_final"
        assert "notes_final" in data
        notes = data["notes_final"].get("notes", {})
        assert "bullets" in notes
        assert "decisions" in notes or "bullets" in notes

        # Switch back to coach and send final
        ws.send_json({
            "session_id": "mode_test",
            "session_mode": "coach",
            "text_delta": "Walk me through a time you resolved a conflict at work.",
            "final": True,
        })
        msg2 = ws.receive_json()
        assert msg2.get("emit") is True
        assert msg2.get("data", {}).get("response_type") == "coach_final"


def test_speaker_change_flush(monkeypatch):
    def fake_route_question(text: str, **kwargs):
        return {"route": "behavioral_story", "intent": "behavioral", "confidence": 0.9, "rationale": ""}

    def fake_retrieve(query: str, k: int = 4, **kwargs):
        return [{"id": "f", "text": "y", "score": 0.9, "meta": {}}]
    monkeypatch.setattr(agent, "route_question", fake_route_question, raising=True)
    monkeypatch.setattr(agent, "retrieve_context", fake_retrieve, raising=True)

    state = AgentState(session_id="s1")
    state.buffer_speaker = "Me"
    state.buffer_text = "I led the migration."
    state.last_token_ts = 0
    detector = EndOfThought(pause_ms=0, min_words=1, max_words=100)

    # Append delta from different speaker -> should trigger flush (pending_speaker_flush)
    append_delta(state, "And we shipped on time.", speaker="Interviewer")
    res = maybe_emit(state, final=False, detector=detector)
    assert res.emit is True
    assert res.kind == "final"
    assert res.reason == "speaker_change"
    assert state.buffer_text.strip() == "And we shipped on time."


def test_repeated_final_text_is_valid_in_separate_turns(monkeypatch):
    import app.pipeline as pipeline
    monkeypatch.setattr(pipeline, "process_turn", lambda st, **kw: {"transcript": st.buffer_text})
    state = AgentState(session_id="s2")
    for speaker in ("A", "B"):
        append_delta(state, "Same exact text.", speaker=speaker)
        result = maybe_emit(state, final=True, detector=EndOfThought())
        assert result.emit
        assert state.buffer_text == ""
    assert len(state.turns) == 2


def test_interim_preserves_text_until_final(monkeypatch):
    import app.pipeline as pipeline
    monkeypatch.setattr(pipeline, "process_turn", lambda st, **kw: {"transcript": st.buffer_text})
    state = AgentState(session_id="interim")
    append_delta(state, "A complete thought.")
    detector = EndOfThought(pause_ms=0, min_words=1)
    assert not maybe_emit(state, final=False, detector=detector).emit
    assert maybe_emit(state, final=True, detector=detector).data["transcript"] == "A complete thought."


def test_ws_delivers_both_speakers_and_legacy_replace_field(monkeypatch, tmp_path):
    monkeypatch.setenv("SESSION_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(agent, "USE_OAI_NOTES", False)
    def no_router(*args, **kwargs):
        raise AssertionError("Notes must not route")
    monkeypatch.setattr(agent, "route_question", no_router)
    with TestClient(app).websocket_connect("/ws") as ws:
        ws.send_json({"session_id": "audit-two-speakers", "session_mode": "notes", "speaker": "A",
                      "mode": "replace", "text_delta": "First thought.", "final": False})
        assert not ws.receive_json()["emit"]
        ws.send_json({"session_id": "audit-two-speakers", "session_mode": "notes", "speaker": "B",
                      "mode": "replace", "text_delta": "Second thought.", "final": True})
        assert [ws.receive_json()["data"]["speaker"] for _ in range(2)] == ["A", "B"]


def test_stt_readiness_never_returns_permanent_key(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "fake-permanent-secret")
    result = TestClient(app).get("/api/stt-config")
    assert result.status_code == 200
    assert "fake-permanent-secret" not in result.text


def test_notes_extraction_heuristic():
    state = AgentState(session_id="s3")
    state.intent_history.append("behavioral")
    agent._update_notes(state, speaker="Alice", text="Action item: Bob will send the report by Friday.")
    assert any("action" in b.lower() or "bob" in b.lower() for b in state.notes.get("action_items", []))
    agent._update_notes(state, speaker="Bob", text="We decided to use API v2.")
    assert len(state.notes.get("decisions", [])) >= 1
    agent._update_notes(state, speaker="Alice", text="What about the timeline?")
    assert len(state.notes.get("open_questions", [])) >= 1
