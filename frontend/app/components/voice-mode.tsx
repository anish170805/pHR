"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Room, RoomEvent, Track } from "livekit-client";
import { Activity, ToolActivity } from "./text-chat";
import { Waveform } from "./waveform";

type ToolEvent = { tool: string; status: "started" | "completed" | "failed" };

type Citation = { citation_id: string; document_id: string; document_title: string; section: string; version: string };
type Line = { id: string; role: "user" | "assistant"; text: string; citations?: Citation[]; partial?: boolean; tools?: ToolEvent[] };
type Session = { session_id: string; conversation_id: string; livekit_url: string; livekit_token: string };

const STAGES: Record<string, string> = {
  understanding: "Understanding your request...",
  searching_policies: "Searching HR/IT policies...",
  checking_records: "Checking employee records...",
  generating: "Generating response...",
};
const AGENT_STATES: Record<string, string> = { listening: "Listening", thinking: "Thinking", speaking: "Speaking" };

async function csrfPost(path: string, body: unknown) {
  await fetch("/api/backend/auth/csrf", { credentials: "same-origin", cache: "no-store" });
  const cookie = document.cookie.split(";").map((p) => p.trim()).find((p) => p.startsWith("phr_csrf="));
  const token = cookie ? decodeURIComponent(cookie.slice("phr_csrf=".length)) : "";
  return fetch(`/api/backend/${path}`, {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json", "X-CSRF-Token": token },
    body: JSON.stringify(body),
  });
}

export function VoiceMode({
  conversationId,
  onConversationId,
  onSessionExpired,
  onConnectionStatus,
}: {
  conversationId: string | null;
  onConversationId: (id: string) => void;
  onSessionExpired: () => void;
  onConnectionStatus: (status: string | null) => void;
}) {
  const [phase, setPhase] = useState<"idle" | "connecting" | "live">("idle");
  const [agentState, setAgentState] = useState("");
  const [stage, setStage] = useState("");
  const [muted, setMuted] = useState(false);
  const [interim, setInterim] = useState("");
  const [lines, setLines] = useState<Line[]>([]);
  const [error, setError] = useState("");
  const [working, setWorking] = useState(false);
  const [tools, setTools] = useState<ToolEvent[]>([]);
  const [micTrack, setMicTrack] = useState<MediaStreamTrack | null>(null);
  const [agentTrack, setAgentTrack] = useState<MediaStreamTrack | null>(null);
  const toolsRef = useRef<ToolEvent[]>([]);
  const endRef = useRef<HTMLDivElement>(null);
  const roomRef = useRef<Room | null>(null);
  const sessionRef = useRef<string | null>(null);
  const audioRef = useRef<HTMLDivElement>(null);

  const stop = useCallback(async () => {
    const room = roomRef.current;
    const sessionId = sessionRef.current;
    roomRef.current = null;
    sessionRef.current = null;
    setPhase("idle");
    setAgentState("");
    setStage("");
    setInterim("");
    setMuted(false);
    setWorking(false);
    setTools([]);
    toolsRef.current = [];
    setMicTrack(null);
    setAgentTrack(null);
    onConnectionStatus(null);
    await room?.disconnect();
    if (sessionId) await csrfPost("voice/session/end", { session_id: sessionId }).catch(() => undefined);
  }, [onConnectionStatus]);

  useEffect(() => () => { void stop(); }, [stop]);
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" }); }, [lines, interim, stage, working, tools]);

  async function start() {
    if (phase !== "idle") return;
    setError("");
    setPhase("connecting");
    const room = new Room();
    roomRef.current = room;
    try {
      const response = await csrfPost("voice/session", conversationId ? { conversation_id: conversationId } : {});
      if (response.status === 401) return onSessionExpired();
      if (!response.ok) throw new Error(response.status === 429 ? "Too many attempts. Please wait." : "Could not start voice mode.");
      const session = (await response.json()) as Session;
      if (roomRef.current !== room) return; // stopped meanwhile
      sessionRef.current = session.session_id;
      onConversationId(session.conversation_id);

      room.on(RoomEvent.TrackSubscribed, (track) => {
        if (track.kind === Track.Kind.Audio) {
          audioRef.current?.appendChild(track.attach());
          setAgentTrack(track.mediaStreamTrack);
        }
      });
      room.on(RoomEvent.TrackUnsubscribed, (track) => track.detach().forEach((el) => el.remove()));
      room.on(RoomEvent.ParticipantAttributesChanged, (_changed, participant) => {
        const state = participant.attributes["lk.agent.state"];
        if (state) setAgentState(state);
      });
      room.on(RoomEvent.Reconnecting, () => onConnectionStatus("Reconnecting"));
      room.on(RoomEvent.Reconnected, () => onConnectionStatus("Connected"));
      room.on(RoomEvent.Disconnected, () => {
        if (roomRef.current === room) {
          setError("Voice disconnected.");
          void stop();
        }
      });
      room.on(RoomEvent.DataReceived, (payload, _participant, _kind, topic) => {
        if (topic !== "phr.voice") return;
        const data = JSON.parse(new TextDecoder().decode(payload));
        if (data.type === "status") {
          setWorking(true);
          setStage(STAGES[data.stage] ?? "");
        }
        if (data.type === "tool") {
          toolsRef.current = [...toolsRef.current, { tool: data.tool, status: data.status }];
          setTools(toolsRef.current);
        }
        if (data.type === "answer") {
          const used = toolsRef.current;
          toolsRef.current = [];
          setTools([]);
          setWorking(false);
          setStage("");
          setLines((prev) => [...prev, { id: crypto.randomUUID(), role: "assistant", text: data.answer, citations: data.citations, partial: data.partial, tools: used }]);
        }
        if (data.type === "error") {
          toolsRef.current = [];
          setTools([]);
          setWorking(false);
          setStage("");
          if (data.code === "UNAUTHENTICATED") onSessionExpired();
          else setError("We couldn’t complete that request.");
        }
      });
      // Live captions of the user's speech only; agent text comes from data messages.
      room.registerTextStreamHandler("lk.transcription", async (reader, info) => {
        const mine = info.identity === room.localParticipant.identity;
        let text = "";
        for await (const chunk of reader) {
          text += chunk;
          if (mine) setInterim(text);
        }
        if (mine && reader.info.attributes?.["lk.transcription_final"] === "true" && text.trim()) {
          setInterim("");
          setWorking(true);
          setLines((prev) => [...prev, { id: crypto.randomUUID(), role: "user", text }]);
        }
      });

      await room.connect(session.livekit_url, session.livekit_token);
      await room.startAudio();
      const publication = await room.localParticipant.setMicrophoneEnabled(true);
      setMicTrack(publication?.track?.mediaStreamTrack ?? null);
      setPhase("live");
      onConnectionStatus("Connected");
    } catch (cause) {
      setError(
        cause instanceof DOMException && cause.name === "NotAllowedError"
          ? "Microphone permission is required."
          : cause instanceof Error ? cause.message : "Could not start voice mode.",
      );
      await stop();
    }
  }

  async function toggleMute() {
    const room = roomRef.current;
    if (!room) return;
    const publication = await room.localParticipant.setMicrophoneEnabled(muted);
    if (publication?.track) setMicTrack(publication.track.mediaStreamTrack);
    setMuted(!muted);
  }

  return (
    <section className="voice-screen" aria-label="Voice mode">
      <div ref={audioRef} hidden />
      <div className="voice-transcript" aria-live="polite">
        {lines.map((line) => (
          <article className={`message-row ${line.role}`} key={line.id}>
            <div className={`message-bubble ${line.role}`}>
              <div className="message-content">{line.text}</div>
              {!!line.tools?.length && <ToolActivity events={line.tools} />}
              {line.partial && <p className="partial-notice">This answer may be incomplete.</p>}
              {!!line.citations?.length && (
                <ol className="citations" aria-label="Sources">
                  {line.citations.map((c) => (
                    <li className="citation-item" key={c.citation_id}>
                      <span className="citation-number">[{c.citation_id}]</span>
                      <span className="citation-title">{c.document_title}</span>
                      <span className="citation-meta">{c.document_id} · {c.section} · v{c.version}</span>
                    </li>
                  ))}
                </ol>
              )}
            </div>
          </article>
        ))}
        {interim && (
          <div className="message-row user"><div className="message-bubble user">{interim}</div></div>
        )}
        {(working || stage) && <Activity label={stage || "Typing..."} events={tools} />}
        <div ref={endRef} />
      </div>
      {error && <p className="chat-error" role="alert">{error}</p>}
      <div className="voice-dock">
        <Waveform track={phase !== "live" ? null : agentState === "speaking" ? agentTrack : muted ? null : micTrack} />
        <p className="voice-state" role="status" aria-live="polite">
          {phase === "connecting" ? "Connecting..." : phase === "idle" ? "Voice is off" : agentState === "speaking" ? "Speaking" : muted ? "Muted" : AGENT_STATES[agentState] ?? "Waiting for agent"}
        </p>
        <div className="voice-controls">
          {phase === "idle" ? (
            <button type="button" onClick={start}>Start</button>
          ) : (
            <>
              <button type="button" onClick={toggleMute} disabled={phase !== "live"} aria-pressed={muted}>{muted ? "Unmute" : "Mute"}</button>
              <button type="button" onClick={() => void stop()}>Stop</button>
            </>
          )}
        </div>
      </div>
    </section>
  );
}
