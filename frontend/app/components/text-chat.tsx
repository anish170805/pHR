"use client";

import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent, type ReactNode } from "react";

type Citation = {
  citation_id: string;
  document_id: string;
  document_title: string;
  section: string;
  version: string;
};

type FailedSource = "RAG" | "MCP";
type StatusStage = "understanding" | "searching_policies" | "checking_records" | "generating";
type ToolEvent = { tool: string; status: "started" | "completed" | "failed" };
type ChatResponse = {
  conversation_id: string;
  answer: string;
  citations: Citation[];
  partial: boolean;
  failed_sources: FailedSource[];
};
type TranscriptMessage = {
  id: number;
  role: "user" | "assistant";
  content: string;
  citations: Citation[];
  partial: boolean;
  failed_sources: FailedSource[];
};
type TranscriptResponse = {
  conversation_id: string;
  title: string;
  messages: TranscriptMessage[];
};
type ApiError = { error?: { code?: string; message?: string } };
type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  tools?: ToolEvent[];
  partial?: boolean;
  failed_sources?: FailedSource[];
};

const stageStatus: Record<StatusStage, string> = {
  understanding: "Understanding your request...",
  searching_policies: "Searching HR/IT policies...",
  checking_records: "Checking employee records...",
  generating: "Generating response...",
};

function getCsrfToken() {
  const tokenCookie = document.cookie.split(";").map((part) => part.trim()).find((part) => part.startsWith("phr_csrf="));
  return tokenCookie ? decodeURIComponent(tokenCookie.slice("phr_csrf=".length)) : null;
}

function citationAnchor(citationId: string) {
  return `citation-${citationId.replace(/[^a-zA-Z0-9_-]/g, "-")}`;
}

function renderAnswer(answer: string, citations: Citation[]) {
  const citationIds = new Set(citations.map((citation) => citation.citation_id));
  const referencePattern = /\[(\d+)\]/g;
  const parts: ReactNode[] = [];
  let cursor = 0;
  for (const match of answer.matchAll(referencePattern)) {
    const offset = match.index ?? 0;
    const citationId = match[1];
    if (offset > cursor) parts.push(answer.slice(cursor, offset));
    if (citationIds.has(citationId)) {
      parts.push(<a className="inline-citation" href={`#${citationAnchor(citationId)}`} key={`${offset}-${citationId}`}>[{citationId}]</a>);
    } else {
      parts.push(match[0]);
    }
    cursor = offset + match[0].length;
  }
  if (cursor < answer.length) parts.push(answer.slice(cursor));
  return parts;
}

function publicSourceName(source: FailedSource) {
  return source === "RAG" ? "HR/IT policies" : "employee records";
}

function errorMessage(data: ApiError, status: number) {
  if (status === 429 || data.error?.code === "RATE_LIMITED") return "You’re sending messages too quickly. Please wait a moment and try again.";
  return data.error?.message || "We couldn’t send your message. Please try again.";
}

class ChatStreamError extends Error {
  code: string;

  constructor(data: ApiError) {
    super(data.error?.message || "We couldn’t send your message. Please try again.");
    this.code = data.error?.code || "INTERNAL";
  }
}

function processSseBlock(
  block: string,
  onStatus: (stage: StatusStage) => void,
  onToolEvent: (event: ToolEvent) => void,
): ChatResponse | null {
  let eventName = "message";
  const dataLines: string[] = [];
  for (const line of block.split(/\r?\n/)) {
    if (line.startsWith("event:")) eventName = line.slice(6).trim();
    else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
  }
  if (!dataLines.length) return null;
  const data = JSON.parse(dataLines.join("\n")) as ChatResponse & ApiError & { stage?: string; tool?: string; status?: string };
  if (eventName === "status") {
    if (typeof data.stage === "string" && data.stage in stageStatus) {
      onStatus(data.stage as StatusStage);
    }
    return null;
  }
  if (eventName === "tool") {
    if (
      typeof data.tool === "string" &&
      (data.status === "started" || data.status === "completed" || data.status === "failed")
    ) {
      onToolEvent({ tool: data.tool, status: data.status });
    }
    return null;
  }
  if (eventName === "error") throw new ChatStreamError(data);
  if (eventName === "final") return data;
  return null;
}

async function readChatStream(
  response: Response,
  onStatus: (stage: StatusStage) => void,
  onToolEvent: (event: ToolEvent) => void,
): Promise<ChatResponse> {
  if (!response.body) throw new Error("The chat connection ended unexpectedly. Please try again.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let result: ChatResponse | null = null;

  while (true) {
    const { done, value } = await reader.read();
    buffer += decoder.decode(value, { stream: !done });
    const blocks = buffer.split(/\r?\n\r?\n/);
    buffer = blocks.pop() ?? "";
    for (const block of blocks) {
      result = processSseBlock(block, onStatus, onToolEvent) ?? result;
    }
    if (done) break;
  }
  if (buffer.trim()) result = processSseBlock(buffer, onStatus, onToolEvent) ?? result;
  if (!result) throw new Error("The chat connection ended before an answer arrived.");
  return result;
}

export function Activity({ label, events }: { label: string; events: ToolEvent[] }) {
  return (
    <div className="message-row assistant">
      <div className="activity" role="status" aria-live="polite">
        <div className="activity-head">
          <span className="dots" aria-hidden="true"><i /><i /><i /></span>
          <span>{label}</span>
        </div>
        <ToolActivity events={events} />
      </div>
    </div>
  );
}

export function ToolActivity({ events }: { events: ToolEvent[] }) {
  if (!events.length) return null;
  return (
    <ul className="tool-activity" aria-label="Tool calls">
      {events.map((event, index) => (
        <li className={`tool-activity-item ${event.status}`} key={`${event.tool}-${index}`}>
          <span>{event.status === "started" ? "Calling tool" : event.status === "completed" ? "Called tool" : "Tool call failed"}</span>
          <code>{event.tool}</code>
        </li>
      ))}
    </ul>
  );
}

export function TextChat({
  conversationId,
  onConversationId,
  onConversationUpdated,
  onBusyChange,
  onSessionExpired,
}: {
  conversationId: string | null;
  onConversationId: (id: string) => void;
  onConversationUpdated?: () => void;
  onBusyChange?: (busy: boolean) => void;
  onSessionExpired: () => void;
}) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState("");
  const [processing, setProcessing] = useState(false);
  const [loadingConversation, setLoadingConversation] = useState(Boolean(conversationId));
  const [activeStatus, setActiveStatus] = useState("");
  const [activeToolEvents, setActiveToolEvents] = useState<ToolEvent[]>([]);
  const [error, setError] = useState("");
  const formRef = useRef<HTMLFormElement>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const textAreaRef = useRef<HTMLTextAreaElement>(null);
  const loadTokenRef = useRef(0);
  const skipLoadRef = useRef<string | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, processing, activeStatus, activeToolEvents]);

  useEffect(() => {
    onBusyChange?.(processing);
  }, [processing, onBusyChange]);

  useEffect(() => {
    const loadToken = ++loadTokenRef.current;
    if (!conversationId) return;
    if (skipLoadRef.current === conversationId) {
      skipLoadRef.current = null;
      return;
    }
    fetch(`/api/backend/conversations/${encodeURIComponent(conversationId)}/messages`, {
      credentials: "same-origin",
      cache: "no-store",
    })
      .then(async (response) => {
        if (loadToken !== loadTokenRef.current) return;
        if (response.status === 401) {
          onSessionExpired();
          return;
        }
        if (response.status === 404) {
          setMessages([]);
          setError("Conversation not found.");
          return;
        }
        if (!response.ok) throw new Error("We couldn’t load this conversation. Please try again.");
        const data = (await response.json()) as TranscriptResponse;
        if (loadToken !== loadTokenRef.current) return;
        setMessages(
          (data.messages ?? []).map((message) => ({
            id: String(message.id),
            role: message.role,
            content: message.content,
            citations: message.citations ?? [],
            partial: message.partial,
            failed_sources: message.failed_sources ?? [],
          })),
        );
      })
      .catch((cause) => {
        if (loadToken !== loadTokenRef.current) return;
        setMessages([]);
        setError(cause instanceof Error ? cause.message : "We couldn’t load this conversation. Please try again.");
      })
      .finally(() => {
        if (loadToken === loadTokenRef.current) setLoadingConversation(false);
      });
  }, [conversationId, onSessionExpired]);

  async function sendMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = draft.trim();
    if (!message || processing || loadingConversation) return;
    const messageId = crypto.randomUUID();
    const toolEvents: ToolEvent[] = [];
    const observeToolEvent = (toolEvent: ToolEvent) => {
      toolEvents.push(toolEvent);
      setActiveToolEvents([...toolEvents]);
    };
    setMessages((previous) => [...previous, { id: messageId, role: "user", content: message }]);
    setDraft("");
    if (textAreaRef.current) textAreaRef.current.style.height = "38px";
    setError("");
    setActiveStatus("");
    setProcessing(true);

    try {
      const csrfResponse = await fetch("/api/backend/auth/csrf", {
        credentials: "same-origin",
        cache: "no-store",
      });
      if (!csrfResponse.ok) throw new Error("We couldn’t verify this request. Please try again.");
      const csrfToken = getCsrfToken();
      if (!csrfToken) throw new Error("We couldn’t verify this request. Refresh the page and try again.");

      const response = await fetch("/api/backend/chat/stream", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json", "X-CSRF-Token": csrfToken },
        body: JSON.stringify({
          message,
          ...(conversationId ? { conversation_id: conversationId } : {}),
        }),
      });
      if (response.status === 401) {
        onSessionExpired();
        return;
      }
      if (!response.ok) {
        const data = (await response.json().catch(() => ({}))) as ApiError;
        throw new Error(errorMessage(data, response.status));
      }

      const result = await readChatStream(
        response,
        (stage) => setActiveStatus(stageStatus[stage]),
        observeToolEvent,
      );
      if (result.conversation_id !== conversationId) {
        skipLoadRef.current = result.conversation_id;
      }
      onConversationId(result.conversation_id);
      onConversationUpdated?.();
      setMessages((previous) => [
        ...previous,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: result.answer,
          citations: result.citations ?? [],
          tools: toolEvents,
          partial: result.partial,
          failed_sources: result.failed_sources ?? [],
        },
      ]);
    } catch (cause) {
      if (cause instanceof ChatStreamError && cause.code === "UNAUTHENTICATED") {
        onSessionExpired();
      } else if (cause instanceof ChatStreamError && cause.code === "RATE_LIMITED") {
        setError("You’re sending messages too quickly. Please wait a moment and try again.");
      } else {
        setError(cause instanceof Error ? cause.message : "We couldn’t send your message. Please try again.");
      }
      if (toolEvents.length) {
        setMessages((previous) => previous.map((item) => item.id === messageId ? { ...item, tools: toolEvents } : item));
      }
    } finally {
      setProcessing(false);
      setActiveStatus("");
      setActiveToolEvents([]);
      textAreaRef.current?.focus();
    }
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      formRef.current?.requestSubmit();
    }
  }

  return (
    <section className="chat-screen" aria-label="Text chat" aria-busy={processing || loadingConversation}>
      <div className="chat-history" aria-live="polite" aria-relevant="additions">
        {loadingConversation && (
          <p className="chat-loading" role="status">Loading conversation...</p>
        )}
        {messages.map((message) => (
          <article className={`message-row ${message.role}`} key={message.id}>
            <div className={`message-bubble ${message.role}`}>
              <div className="message-content">{message.role === "assistant" ? renderAnswer(message.content, message.citations ?? []) : message.content}</div>
              {message.tools?.length ? <ToolActivity events={message.tools} /> : null}
              {message.role === "assistant" && message.partial && (
                <p className="partial-notice">This answer may be incomplete{message.failed_sources?.length ? ` because ${message.failed_sources.map(publicSourceName).join(" and ")} could not be checked` : ""}.</p>
              )}
              {message.role === "assistant" && !message.partial && !!message.failed_sources?.length && (
                <p className="partial-notice">We couldn’t check {message.failed_sources.map(publicSourceName).join(" and ")} for this answer.</p>
              )}
              {message.role === "assistant" && !!message.citations?.length && (
                <ol className="citations" aria-label="Sources">
                  {message.citations.map((citation) => (
                    <li id={citationAnchor(citation.citation_id)} className="citation-item" key={citation.citation_id}>
                      <span className="citation-number">[{citation.citation_id}]</span>
                      <span className="citation-title">{citation.document_title}</span>
                      <span className="citation-meta">{citation.document_id} · {citation.section} · v{citation.version}</span>
                    </li>
                  ))}
                </ol>
              )}
            </div>
          </article>
        ))}
        {processing && <Activity label={activeStatus || "Typing..."} events={activeToolEvents} />}
        <div ref={endRef} />
      </div>

      <div className="composer-area">
        {error && <p className="chat-error" role="alert">{error}</p>}
        <form ref={formRef} className="chat-composer" onSubmit={sendMessage}>
          <label className="sr-only" htmlFor="chat-message">Message pHR</label>
          <textarea
            ref={textAreaRef}
            id="chat-message"
            className="chat-textarea"
            value={draft}
            onChange={(event) => {
              setDraft(event.target.value);
              event.target.style.height = "auto";
              event.target.style.height = `${Math.min(event.target.scrollHeight, 160)}px`;
            }}
            onKeyDown={handleKeyDown}
            placeholder="Message pHR"
            rows={1}
            disabled={processing || loadingConversation}
          />
          <button className="send-button" type="submit" aria-label="Send message" disabled={!draft.trim() || processing || loadingConversation}>
            <svg aria-hidden="true" viewBox="0 0 20 20" width="18" height="18" fill="none">
              <path d="M10 15.5V4.5m0 0L5.5 9m4.5-4.5L14.5 9" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>
        </form>
        <p className="composer-hint">Enter to send · Shift+Enter for a new line</p>
      </div>
    </section>
  );
}
