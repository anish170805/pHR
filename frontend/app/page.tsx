"use client";

import { type FormEvent, useEffect, useState } from "react";
import { AppShell } from "./components/app-shell";
import { TextChat } from "./components/text-chat";
import { VoiceMode } from "./components/voice-mode";

type Identity = { employee_id: string; full_name: string };
type ApiError = { error?: { code?: string; message?: string } };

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
  const [connectionStatus, setConnectionStatus] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchCurrentUser().then((user) => { if (active) setIdentity(user); })
      .catch((cause: unknown) => { if (active) setError(cause instanceof Error ? cause.message : "Unable to check your session."); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, []);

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
      setIdentity(null);
      setMode(null);
      setConversationId(null);
      setEmployeeId("");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "We couldn’t end your session. Please try again.");
    }
  }

  if (loading) return <main className="screen" aria-busy="true"><span className="wordmark">pHR</span></main>;

  if (identity) return (
    <AppShell mode={mode ?? "selection"} employeeId={identity.employee_id} conversationId={mode ? conversationId : null} connectionStatus={mode === "voice" ? connectionStatus : null} onLogout={handleLogout}>
      {mode === "text" ? (
        <>
        <button className="back-button chat-back" type="button" onClick={() => setMode(null)}>← Back to modes</button>
        <TextChat
          conversationId={conversationId}
          onConversationId={setConversationId}
          onSessionExpired={() => {
            setIdentity(null);
            setMode(null);
            setError("Your session expired. Please log in again.");
          }}
        />
        </>
      ) : mode === "voice" ? (
        <>
          <VoiceMode
            conversationId={conversationId}
            onConversationId={setConversationId}
            onConnectionStatus={setConnectionStatus}
            onSessionExpired={() => {
              setIdentity(null);
              setMode(null);
              setError("Your session expired. Please log in again.");
            }}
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
