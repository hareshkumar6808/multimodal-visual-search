import type { AnalyzeResponse, CaptureResult, ConversationDetail, ExpertSelection, FileMetadata, LiveProgressEvent } from "./types/api";

export interface Attachment {
  id: string;
  type: "image" | "file";
  previewUrl: string;
  captureId?: string;
  file?: File;
  metadata?: FileMetadata;
  filename?: string;
  size?: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  attachments?: Attachment[];
  timestamp: number;
  status?: "sending" | "complete" | "error";
  response?: AnalyzeResponse;
  error?: string;
  progress?: LiveProgressEvent[];
}

export interface Conversation {
  id: string;
  messages: ChatMessage[];
  activeCaptureId?: string;
  expertSelection: ExpertSelection;
  createdAt: number;
  updatedAt: number;
}

export interface ConversationState {
  conversation: Conversation;
  draftAttachment: Attachment | null;
  draftFiles: Attachment[];
  capture: CaptureResult | null;
}

export function emptyConversation(id: string, now = Date.now()): ConversationState {
  return {
    conversation: { id, messages: [], expertSelection: { mode: "auto", expert_id: null }, createdAt: now, updatedAt: now },
    draftAttachment: null,
    draftFiles: [],
    capture: null,
  };
}

export function conversationFromCapture(
  id: string,
  capture: CaptureResult,
  attachmentId: string,
): ConversationState {
  return {
    conversation: {
      id,
      expertSelection: { mode: "auto", expert_id: null },
      messages: [],
      activeCaptureId: capture.capture_id,
      createdAt: capture.captured_at_ms,
      updatedAt: capture.captured_at_ms,
    },
    draftAttachment: {
      id: attachmentId,
      type: "image",
      previewUrl: capture.image_data_url,
      captureId: capture.capture_id,
    },
    capture,
    draftFiles: [],
  };
}

export function canSend(state: ConversationState, text: string, loading: boolean): boolean {
  return !loading && (text.trim().length > 0 || state.draftAttachment !== null || state.draftFiles.length > 0);
}

export function removeDraftAttachment(state: ConversationState): ConversationState {
  return { ...state, draftAttachment: null };
}

export function appendPendingTurn(
  state: ConversationState,
  text: string,
  userId: string,
  assistantId: string,
  now = Date.now(),
): ConversationState {
  const user: ChatMessage = {
    id: userId,
    role: "user",
    content: text.trim(),
    attachments: [...(state.draftAttachment ? [state.draftAttachment] : []), ...state.draftFiles],
    timestamp: now,
    status: "complete",
  };
  const assistant: ChatMessage = {
    id: assistantId,
    role: "assistant",
    content: "",
    timestamp: now + 1,
    status: "sending",
  };
  return {
    ...state,
    conversation: {
      ...state.conversation,
      messages: [...state.conversation.messages, user, assistant],
      updatedAt: now + 1,
    },
    draftAttachment: null,
    draftFiles: [],
  };
}

export function resolveAssistant(
  state: ConversationState,
  assistantId: string,
  response: AnalyzeResponse,
): ConversationState {
  if (!state.conversation.messages.some((message) => message.id === assistantId)) return state;
  const content = response.answer
    ?? (response.suggested_actions.length
      ? `Suggested actions: ${response.suggested_actions.join(", ")}`
      : "No answer was returned.");
  return {
    ...state,
    conversation: {
      ...state.conversation,
      id: response.conversation_id ?? state.conversation.id,
      messages: state.conversation.messages.map((message) =>
        message.id === assistantId
          ? {
              ...message,
              id: response.message_id ?? message.id,
              content,
              status: "complete" as const,
              response,
              progress: undefined,
            }
          : message,
      ),
      updatedAt: Date.now(),
    },
  };
}

export function failAssistant(
  state: ConversationState,
  assistantId: string,
  error: string,
): ConversationState {
  return {
    ...state,
    conversation: {
      ...state.conversation,
      messages: state.conversation.messages.map((message) =>
        message.id === assistantId
          ? { ...message, content: "Request failed.", status: "error" as const, error }
          : message,
      ),
      updatedAt: Date.now(),
    },
  };
}

export function interruptAssistant(
  state: ConversationState,
  assistantId: string,
  error: string,
  partialText?: string,
): ConversationState {
  return {
    ...state,
    conversation: {
      ...state.conversation,
      messages: state.conversation.messages.map((message) =>
        message.id === assistantId
          ? {
              ...message,
              content: partialText || message.content || "Request interrupted.",
              status: "error" as const,
              error,
            }
          : message,
      ),
      updatedAt: Date.now(),
    },
  };
}

export function updateAssistantProgress(
  state: ConversationState,
  assistantId: string,
  progress: LiveProgressEvent[],
): ConversationState {
  return {
    ...state,
    conversation: {
      ...state.conversation,
      messages: state.conversation.messages.map((message) =>
        message.id === assistantId ? { ...message, progress } : message,
      ),
      updatedAt: Date.now(),
    },
  };
}

export function appendAssistantDelta(
  state: ConversationState,
  assistantId: string,
  delta: string,
): ConversationState {
  return {
    ...state,
    conversation: {
      ...state.conversation,
      messages: state.conversation.messages.map((message) =>
        message.id === assistantId
          ? { ...message, content: message.content + delta, status: "sending" as const }
          : message,
      ),
      updatedAt: Date.now(),
    },
  };
}

export function completeAssistantStream(
  state: ConversationState,
  assistantId: string,
): ConversationState {
  return {
    ...state,
    conversation: {
      ...state.conversation,
      messages: state.conversation.messages.map((message) =>
        message.id === assistantId ? { ...message, status: "complete" as const } : message,
      ),
      updatedAt: Date.now(),
    },
  };
}

export function retryAssistant(state: ConversationState, assistantId: string): ConversationState {
  return {
    ...state,
    conversation: {
      ...state.conversation,
      messages: state.conversation.messages.map((message) =>
        message.id === assistantId
          ? { ...message, content: "", status: "sending" as const, error: undefined, progress: undefined }
          : message,
      ),
    },
  };
}

export function restoreConversation(detail: ConversationDetail, files: Record<string, FileMetadata> = {}): ConversationState {
  const attachment: Attachment | undefined = detail.image_data_url
    ? {
        id: `stored-${detail.capture_id}`,
        type: "image",
        previewUrl: detail.image_data_url,
        captureId: detail.capture_id,
      }
    : undefined;
  let imageAttached = false;
  return {
    conversation: {
      id: detail.id,
      expertSelection: detail.expert_selection ?? { mode: "auto", expert_id: null },
      activeCaptureId: detail.capture_id,
      createdAt: detail.created_at,
      updatedAt: detail.updated_at,
      messages: detail.messages.map((message) => {
        const attachments: Attachment[] = [];
        if (message.has_image && attachment && !imageAttached) {
          attachments.push(attachment);
          imageAttached = true;
        }
        for (const id of message.attachment_ids ?? []) {
          const metadata = files[id];
          attachments.push({ id, type: metadata?.mime.startsWith("image/") ? "image" : "file",
            previewUrl: metadata?.preview_url ?? "", metadata,
            filename: metadata?.name ?? "Deleted or unavailable attachment", size: metadata?.size });
        }
        return {
          id: message.id,
          role: message.role,
          content: message.content,
          attachments,
          timestamp: message.timestamp,
          status: "complete",
          response: message.response ?? undefined,
        };
      }),
    },
    draftAttachment: null,
    draftFiles: [],
    capture: null,
  };
}

export function setExpertSelection(state: ConversationState, expertId: string): ConversationState {
  return { ...state, conversation: { ...state.conversation,
    expertSelection: expertId ? { mode: "manual", expert_id: expertId } : { mode: "auto", expert_id: null } } };
}
