"use client";

import Link from "next/link";
import { useState, type ReactNode } from "react";

type AppShellProps = {
  mode: "selection" | "text" | "voice";
  employeeId: string;
  conversationId?: string | null;
  connectionStatus?: string | null;
  onLogout: () => void;
  children: ReactNode;
};

const modeLabels = {
  selection: "Choose a mode",
  text: "Text Chat",
  voice: "Voice Mode",
};

export function AppShell({
  mode,
  employeeId,
  conversationId,
  connectionStatus,
  onLogout,
  children,
}: AppShellProps) {
  const [copyMessage, setCopyMessage] = useState("");

  async function copyConversationId() {
    if (!conversationId) return;
    try {
      await navigator.clipboard.writeText(conversationId);
      setCopyMessage("Copied");
      window.setTimeout(() => setCopyMessage(""), 1600);
    } catch {
      setCopyMessage("Copy unavailable");
      window.setTimeout(() => setCopyMessage(""), 2400);
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <Link className="wordmark topbar-wordmark" href="/" aria-label="pHR home">pHR</Link>
        <span className="topbar-mode">{modeLabels[mode]}</span>
        <div className="topbar-meta">
          <div className="meta-item">
            <span className="meta-label">Employee</span>
            <span className="meta-value">{employeeId}</span>
          </div>
          <div className="meta-item conversation-meta">
            <span className="meta-label">Conversation</span>
            <span className="conversation-value">
              <span className="meta-value" title={conversationId ?? undefined}>{conversationId || "Not started"}</span>
              <button
                className="copy-button"
                type="button"
                aria-label={conversationId ? "Copy conversation ID" : "Conversation ID not available yet"}
                title={conversationId ? "Copy conversation ID" : "Conversation ID not available yet"}
                onClick={copyConversationId}
                disabled={!conversationId}
              >
                <svg aria-hidden="true" viewBox="0 0 16 16" width="14" height="14" fill="none">
                  <rect x="5.25" y="2.25" width="8.5" height="10.5" rx="1.5" stroke="currentColor" />
                  <path d="M10.5 13.75v.5A1.5 1.5 0 0 1 9 15.75H3A1.5 1.5 0 0 1 1.5 14.25v-9A1.5 1.5 0 0 1 3 3.75h.5" stroke="currentColor" />
                </svg>
              </button>
              <span className="copy-feedback" aria-live="polite">{copyMessage}</span>
            </span>
          </div>
          {connectionStatus && (
            <div className="meta-item connection-meta" role="status">
              <span className="connection-dot" aria-hidden="true" />
              <span className="meta-value">{connectionStatus}</span>
            </div>
          )}
        </div>
        <button className="logout" type="button" onClick={onLogout}>Log out</button>
      </header>
      <main className={`shell-content${mode === "text" ? " chat-shell-content" : ""}`}>{children}</main>
    </div>
  );
}
