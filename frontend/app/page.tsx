"use client";

import { type FormEvent, useCallback, useEffect, useState } from "react";
import { AppShell } from "./components/app-shell";
import { ConversationSidebar, type ConversationSummary } from "./components/conversation-sidebar";
import { TextChat } from "./components/text-chat";
import { VoiceMode } from "./components/voice-mode";

type Identity = { employee_id: string; full_name: string };
type ApiError = { error?: { code?: string; message?: string } };
const CONVERSATION_ID_PATTERN = /^[A-Za-z0-9_-]{1,128}$/;

async function fetchCurrentUser(): Promise<Identity | null> {
  const response = await fetch("/api/backend/auth/me", { credentials: "same-origin", cache: "no-store" });
  if (response.status === 401) return null;
  if (!response.ok) throw new Error("We couldn’t check your session. Please try again.");
  const data = (await response.json()) as Identity;
  return { employee_id: data.employee_id, full_name: data.full_name };
}

function csrfToken(): string | null {
  const prefix = "phr_csrf=";
  const cookie = document.cookie.split(";").map((part) => part.trim()).find((part) => part.startsWith(prefix));
  return cookie ? decodeURIComponent(cookie.slice(prefix.length)) : null;
}

function safeError(data: ApiError, status: number) {
  if (status === 429 || data.error?.code === "RATE_LIMITED") return "Too many login attempts. Please wait a moment and try again.";
  if (status === 401) return "Invalid employee ID or password.";
  return data.error?.message || "We couldn’t sign you in. Please try again.";
}

export default function Home() {
  const [identity, setIdentity] = useState<Identity | null>(null);
  const [employeeId, setEmployeeId] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [mode, setMode] = useState<"text" | "voice" | null>(null);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [voiceConversationId, setVoiceConversationId] = useState<string | null>(null);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [conversationsLoading, setConversationsLoading] = useState(false);
  const [conversationsError, setConversationsError] = useState("");
  const [chatBusy, setChatBusy] = useState(false);
  const [chatViewKey, setChatViewKey] = useState(0);
  const [connectionStatus, setConnectionStatus] = useState<string | null>(null);

  const handleSessionExpired = useCallback(() => {
    if (typeof window !== "undefined") {
      window.history.replaceState({}, "", window.location.pathname);
    }
    setIdentity(null);
    setMode(null);
    setConversationId(null);
    setVoiceConversationId(null);
    setConversations([]);
    setConversationsError("");
    setChatBusy(false);
    setError("Your session expired. Please log in again.");
  }, []);

  useEffect(() => {
    let active = true;
    fetchCurrentUser().then((user) => { if (active) setIdentity(user); })
      .catch((cause: unknown) => { if (active) setError(cause instanceof Error ? cause.message : "Unable to check your session."); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    const requested = new URLSearchParams(window.location.search).get("c");
    if (requested && CONVERSATION_ID_PATTERN.test(requested)) {
      queueMicrotask(() => {
        setConversationId(requested);
        setMode("text");
      });
    }
  }, []);

  useEffect(() => {
    if (mode === null) return;
    const url = new URL(window.location.href);
    if (mode === "text" && conversationId) url.searchParams.set("c", conversationId);
    else url.searchParams.delete("c");
    const next = `${url.pathname}${url.search}${url.hash}`;
    if (next !== `${window.location.pathname}${window.location.search}${window.location.hash}`) {
      window.history.replaceState({}, "", next);
    }
  }, [mode, conversationId]);

  const loadConversations = useCallback(async () => {
    setConversationsLoading(true);
    setConversationsError("");
    try {
      const response = await fetch("/api/backend/conversations", {
        credentials: "same-origin",
        cache: "no-store",
      });
      if (response.status === 401) {
        handleSessionExpired();
        return;
      }
      if (!response.ok) throw new Error("We couldn’t load your chats. Please try again.");
      const data = (await response.json()) as { conversations?: ConversationSummary[] };
      setConversations(Array.isArray(data.conversations) ? data.conversations : []);
    } catch (cause) {
      setConversationsError(cause instanceof Error ? cause.message : "We couldn’t load your chats. Please try again.");
    } finally {
      setConversationsLoading(false);
    }
  }, [handleSessionExpired]);

  useEffect(() => {
    if (!identity) return;
    let active = true;
    queueMicrotask(() => {
      if (active) void loadConversations();
    });
    return () => {
      active = false;
    };
  }, [identity, loadConversations]);

  async function handleLogin(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (submitting || !employeeId.trim() || !password) return;
    setSubmitting(true);
    setError("");
    try {
      const csrfResponse = await fetch("/api/backend/auth/csrf", { credentials: "same-origin", cache: "no-store" });
      if (!csrfResponse.ok) throw new Error("We couldn’t start a secure sign-in. Please try again.");
      const token = csrfToken();
      if (!token) throw new Error("We couldn’t verify this sign-in. Refresh the page and try again.");

      const response = await fetch("/api/backend/auth/login", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json", "X-CSRF-Token": token },
        body: JSON.stringify({ employee_id: employeeId.trim(), password }),
      });
      if (!response.ok) {
        const data = (await response.json().catch(() => ({}))) as ApiError;
        throw new Error(safeError(data, response.status));
      }
      const user = await fetchCurrentUser();
      if (!user) throw new Error("Your session could not be confirmed. Please sign in again.");
      setIdentity(user);
      setError("");
      setPassword("");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "We couldn’t sign you in. Please try again.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleLogout() {
    setError("");
    try {
      const csrfResponse = await fetch("/api/backend/auth/csrf", { credentials: "same-origin", cache: "no-store" });
      if (!csrfResponse.ok) throw new Error("We couldn’t securely end your session. Please try again.");
      const token = csrfToken();
      if (!token) throw new Error("We couldn’t verify this request. Refresh the page and try again.");
      const response = await fetch("/api/backend/auth/logout", {
        method: "POST", credentials: "same-origin", headers: { "X-CSRF-Token": token },
      });
      if (!response.ok) throw new Error("We couldn’t end your session. Please try again.");
      window.history.replaceState({}, "", window.location.pathname);
      setIdentity(null);
      setMode(null);
      setConversationId(null);
      setVoiceConversationId(null);
      setConversations([]);
      setConversationsError("");
      setChatBusy(false);
      setEmployeeId("");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "We couldn’t end your session. Please try again.");
    }
  }

  const handleConversationId = useCallback((nextId: string) => {
    setConversationId(nextId);
  }, []);

  const handleConversationUpdated = useCallback(() => {
    void loadConversations();
  }, [loadConversations]);

  const handleSelectConversation = useCallback((nextId: string) => {
    if (chatBusy) return;
    setMode("text");
    setConversationId(nextId);
    setChatViewKey((value) => value + 1);
  }, [chatBusy]);

  const handleNewChat = useCallback(() => {
    if (chatBusy) return;
    setMode("text");
    setConversationId(null);
    setChatViewKey((value) => value + 1);
  }, [chatBusy]);

  const handleDeleteConversation = useCallback(async (idToDelete: string) => {
    if (chatBusy) return;
    setConversationsError("");
    try {
      const csrfResponse = await fetch("/api/backend/auth/csrf", {
        credentials: "same-origin",
        cache: "no-store",
      });
      if (!csrfResponse.ok) throw new Error("We couldn’t verify this request. Please try again.");
      const token = csrfToken();
      if (!token) throw new Error("We couldn’t verify this request. Refresh the page and try again.");
      const response = await fetch(`/api/backend/conversations/${encodeURIComponent(idToDelete)}`, {
        method: "DELETE",
        credentials: "same-origin",
        headers: { "X-CSRF-Token": token },
      });
      if (response.status === 401) {
        handleSessionExpired();
        return;
      }
      if (!response.ok && response.status !== 204) {
        const data = (await response.json().catch(() => ({}))) as ApiError;
        throw new Error(data.error?.message || "We couldn’t delete this chat. Please try again.");
      }
      setConversations((previous) => previous.filter((item) => item.conversation_id !== idToDelete));
      if (conversationId === idToDelete) {
        setConversationId(null);
        setChatViewKey((value) => value + 1);
      }
    } catch (cause) {
      setConversationsError(cause instanceof Error ? cause.message : "We couldn’t delete this chat. Please try again.");
    }
  }, [chatBusy, conversationId, handleSessionExpired]);

  if (loading) return <main className="screen" aria-busy="true"><span className="wordmark">pHR</span></main>;

  if (identity) return (
    <AppShell
      mode={mode ?? "selection"}
      employeeId={identity.employee_id}
      conversationId={mode === "text" ? conversationId : mode === "voice" ? voiceConversationId : null}
      connectionStatus={mode === "voice" ? connectionStatus : null}
      onLogout={handleLogout}
    >
      {mode === "text" ? (
        <div className="chat-workspace">
          <ConversationSidebar
            conversations={conversations}
            activeConversationId={conversationId}
            loading={conversationsLoading}
            error={conversationsError}
            disabled={chatBusy}
            onSelect={handleSelectConversation}
            onNew={handleNewChat}
            onDelete={handleDeleteConversation}
          />
          <div className="chat-main">
            <button
              className="back-button chat-back"
              type="button"
              onClick={() => setMode(null)}
              disabled={chatBusy}
            >
              ← Back to modes
            </button>
            <TextChat
              key={chatViewKey}
              conversationId={conversationId}
              onConversationId={handleConversationId}
              onConversationUpdated={handleConversationUpdated}
              onBusyChange={setChatBusy}
              onSessionExpired={handleSessionExpired}
            />
          </div>
        </div>
      ) : mode === "voice" ? (
        <>
          <VoiceMode
            conversationId={voiceConversationId}
            onConversationId={setVoiceConversationId}
            onConnectionStatus={setConnectionStatus}
            onSessionExpired={handleSessionExpired}
          />
          <button className="back-button" type="button" onClick={() => setMode(null)}>Back to modes</button>
        </>
      ) : (
        <section className="choice-wrap" aria-labelledby="choice-heading">
          <h1 id="choice-heading" className="choice-title">How can we help?</h1>
          <div className="mode-grid">
            <button className="mode-card" onClick={() => setMode("text")}>
              <span className="mode-icon" aria-hidden="true">↵</span><span className="mode-name">Text Chat</span><span className="mode-description">Ask about HR and IT policies or your employee records.</span>
            </button>
            <button className="mode-card" onClick={() => setMode("voice")}>
              <span className="mode-icon" aria-hidden="true">◖</span><span className="mode-name">Voice Mode</span><span className="mode-description">Have a conversation with the employee helpdesk.</span>
            </button>
          </div>
          {error && <p className="error-message" role="alert">{error}</p>}
        </section>
      )}
    </AppShell>
  );

  return (
    <main className="screen login-screen">
      <section className="login-panel" aria-labelledby="login-heading">
        <span className="wordmark login-wordmark" aria-label="pHR">pHR</span>
        <h1 id="login-heading" className="sr-only">Sign in to pHR</h1>
        <form className="login-form" onSubmit={handleLogin}>
          <label htmlFor="employee-id">Employee ID</label>
          <input id="employee-id" name="employee_id" autoComplete="username" autoCapitalize="characters" value={employeeId} onChange={(event) => setEmployeeId(event.target.value)} required disabled={submitting} />
          <label htmlFor="password">Password</label>
          <input id="password" name="password" type="password" autoComplete="current-password" value={password} onChange={(event) => setPassword(event.target.value)} required disabled={submitting} />
          {error && <p className="error-message" role="alert">{error}</p>}
          <button className="login-button" type="submit" disabled={submitting || !employeeId.trim() || !password}>{submitting ? "Signing in…" : "Log in"}</button>
        </form>
      </section>
    </main>
  );
}
