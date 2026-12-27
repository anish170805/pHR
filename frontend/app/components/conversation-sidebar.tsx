export type ConversationSummary = {
  conversation_id: string;
  title: string;
  created_at: string;
  updated_at: string;
};

type ConversationSidebarProps = {
  conversations: ConversationSummary[];
  activeConversationId: string | null;
  loading: boolean;
  error: string;
  disabled: boolean;
  onSelect: (conversationId: string) => void;
  onNew: () => void;
  onDelete: (conversationId: string) => void;
};

function formatUpdated(value: string) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function ConversationSidebar({
  conversations,
  activeConversationId,
  loading,
  error,
  disabled,
  onSelect,
  onNew,
  onDelete,
}: ConversationSidebarProps) {
  return (
    <aside className="chat-sidebar" aria-label="Chat history">
      <div className="sidebar-head">
        <h2 className="sidebar-title">Chats</h2>
        <button
          className="new-chat-button"
          type="button"
          onClick={onNew}
          disabled={disabled}
        >
          New chat
        </button>
      </div>
      {error && <p className="sidebar-error" role="alert">{error}</p>}
      {loading && conversations.length === 0 ? (
        <p className="sidebar-empty">Loading chats...</p>
      ) : conversations.length === 0 ? (
        <p className="sidebar-empty">No previous chats yet.</p>
      ) : (
        <ul className="conversation-list">
          {conversations.map((conversation) => {
            const active = conversation.conversation_id === activeConversationId;
            return (
              <li
                className={`conversation-item${active ? " active" : ""}`}
                key={conversation.conversation_id}
              >
                <button
                  className="conversation-select"
                  type="button"
                  onClick={() => onSelect(conversation.conversation_id)}
                  disabled={disabled}
                  aria-current={active ? "true" : undefined}
                  title={conversation.title}
                >
                  <span className="conversation-title">{conversation.title}</span>
                  <span className="conversation-time">
                    {formatUpdated(conversation.updated_at)}
                  </span>
                </button>
                <button
                  className="conversation-delete"
                  type="button"
                  onClick={() => onDelete(conversation.conversation_id)}
                  disabled={disabled}
                  aria-label={`Delete ${conversation.title}`}
                  title="Delete chat"
                >
                  ×
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </aside>
  );
}
