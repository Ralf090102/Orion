/**
 * Typed API client utilities for Orion backend
 * Simple fetch wrappers with proper error handling
 */

import { BACKEND_URL } from '$lib/utils/backendUrl';

/**
 * API error class for better error handling
 */
export class APIError extends Error {
	constructor(
		message: string,
		public status: number,
		public data?: unknown
	) {
		super(message);
		this.name = 'APIError';
	}
}

/**
 * Type definitions for API responses
 */
export interface Session {
	session_id: string;
	created_at: string;
	updated_at: string;
	message_count: number;
	metadata: Record<string, unknown>;
	messages?: Array<{
		role: 'user' | 'assistant';
		content: string;
		timestamp: string;
	}>;
}

export interface SessionResponse {
	status: string;
	message: string;
	session: Session;
	session_id?: string;
}

export interface SessionListResponse {
	status: string;
	sessions: Session[];
}

/** One file in the knowledge base */
export interface StoredDocument {
	id: string;
	name: string;
	folder: string;
	type: string;
	passages: number;
	ingested_at: string | null;
	/** null if the drive didn't answer in time */
	on_disk: boolean | null;
}

/**
 * Generic fetch wrapper with error handling
 */
async function fetchAPI<T>(
	endpoint: string,
	options: RequestInit = {}
): Promise<T> {
	const url = `${BACKEND_URL}${endpoint}`;
	
	try {
		const response = await fetch(url, {
			...options,
			headers: {
				'Content-Type': 'application/json',
				...options.headers,
			},
		});

		if (!response.ok) {
			const errorData = await response.json().catch(() => null);
			throw new APIError(
				errorData?.detail || `HTTP ${response.status}: ${response.statusText}`,
				response.status,
				errorData
			);
		}

		return await response.json();
	} catch (err) {
		if (err instanceof APIError) {
			throw err;
		}
		throw new APIError(
			err instanceof Error ? err.message : 'Network error',
			0
		);
	}
}

/**
 * API client methods
 */
export const api = {
	// Session management
	sessions: {
		create: (metadata?: Record<string, unknown>) =>
			fetchAPI<SessionResponse>('/api/chat/sessions', {
				method: 'POST',
				body: JSON.stringify({ metadata }),
			}),

		get: (sessionId: string) =>
			fetchAPI<SessionResponse>(`/api/chat/sessions/${sessionId}`),

		list: () =>
			fetchAPI<SessionListResponse>('/api/chat/sessions'),

		delete: (sessionId: string) =>
			fetchAPI<{ status: string }>(`/api/chat/sessions/${sessionId}`, {
				method: 'DELETE',
			}),

		update: (sessionId: string, data: { metadata?: Record<string, unknown> }) =>
			fetchAPI<{ session: unknown }>(`/api/chat/sessions/${sessionId}`, {
				method: 'PATCH',
				body: JSON.stringify(data),
			}),
	},

	// Message management
	messages: {
		delete: (sessionId: string, messageId: string) =>
			fetchAPI<{ status: string }>(`/api/chat/sessions/${sessionId}/messages/${messageId}`, {
				method: 'DELETE',
			}),
	},

	// RAG queries
	rag: {
		query: (query: string, options?: { k?: number; enable_reranking?: boolean }) =>
			fetchAPI<{ results: unknown[] }>('/api/query', {
				method: 'POST',
				body: JSON.stringify({ query, ...options }),
			}),

		ask: (query: string, options?: { k?: number; include_sources?: boolean }) =>
			fetchAPI<{ answer: string; sources?: unknown[] }>('/api/ask', {
				method: 'POST',
				body: JSON.stringify({ query, ...options }),
			}),
	},

	// Ingestion
	ingestion: {
		ingest: (path: string, clearExisting = false) =>
			fetchAPI<{ task_id: string }>('/api/ingest', {
				method: 'POST',
				body: JSON.stringify({ path, clear_existing: clearExisting }),
			}),

		status: (taskId: string) =>
			fetchAPI<{ status: string; progress: number }>(`/api/ingest/tasks/${taskId}`),

		clear: () =>
			fetchAPI<{ status: string }>('/api/ingest/clear', {
				method: 'POST',
			}),
	},

	// Documents
	documents: {
		list: async () =>
			(await fetchAPI<{ documents: StoredDocument[] }>('/api/documents')).documents,

		delete: (id: string) =>
			fetchAPI<{ id: string; passages: number }>(`/api/documents/${id}`, {
				method: 'DELETE',
			}),
	},

	// Health & Config
	health: () => fetchAPI<{ status: string }>('/health'),
	
	config: () => fetchAPI<Record<string, unknown>>('/api/config'),

	// Speech - STT & TTS
	speech: {
		// Speech-to-Text
		transcribe: async (audioFile: File, language?: string) => {
			const formData = new FormData();
			formData.append('audio', audioFile);
			if (language) {
				formData.append('language', language);
			}

			const response = await fetch(`${BACKEND_URL}/api/speech/transcribe`, {
				method: 'POST',
				body: formData,
			});

			if (!response.ok) {
				const errorData = await response.json().catch(() => null);
				throw new APIError(
					errorData?.detail || `HTTP ${response.status}: ${response.statusText}`,
					response.status,
					errorData
				);
			}

			return await response.json() as {
				text: string;
				language: string;
				duration: number;
				model_info: Record<string, unknown>;
			};
		},

		// Text-to-Speech
		// Not routed through fetchAPI(): that helper always calls
		// response.json(), but /api/speech/synthesize returns raw binary
		// audio (WAV/MP3/opus), not JSON -- calling .json() on it would
		// throw a parse error every time. Same direct-fetch pattern as
		// transcribe() above, and as ChatMessage.svelte's read-aloud and
		// the Speech settings page's preview buttons already use.
		synthesize: async (text: string, options?: {
			language?: string;
			voice?: string;
			speed?: number;
			format?: 'mp3' | 'wav' | 'opus';
		}) => {
			const response = await fetch(`${BACKEND_URL}/api/speech/synthesize`, {
				method: 'POST',
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify({ text, ...options }),
			});

			if (!response.ok) {
				const errorData = await response.json().catch(() => null);
				throw new APIError(
					errorData?.detail || `HTTP ${response.status}: ${response.statusText}`,
					response.status,
					errorData
				);
			}

			return await response.blob();
		},

		// Whisper Configuration
		getWhisperConfig: () =>
			fetchAPI<{
				status: string;
				config: {
					model_size: string;
					device: string;
					compute_type: string;
					language: string | null;
					model_cache_dir: string;
				};
				requires_reload: boolean;
			}>('/api/speech/config/whisper'),

		updateWhisperConfig: (config: {
			model_size?: 'tiny' | 'base' | 'small' | 'medium' | 'large' | 'large-v2' | 'large-v3';
			device?: 'auto' | 'cpu' | 'cuda';
			compute_type?: 'int8' | 'float16' | 'float32';
			language?: string | null;
		}) =>
			fetchAPI<{
				status: string;
				message: string;
				config: {
					model_size: string;
					device: string;
					compute_type: string;
					language: string | null;
					model_cache_dir: string;
				};
				requires_reload: boolean;
			}>('/api/speech/config/whisper', {
				method: 'PATCH',
				body: JSON.stringify(config),
			}),

		// Health check
		health: () =>
			fetchAPI<{
				status: string;
				stt_available: boolean;
				tts_available: boolean;
				whisper_loaded: boolean;
				whisper_config: Record<string, unknown>;
				tts_engine: string | null;
			}>('/api/speech/health'),
	},
};

import { BACKEND_WS } from '$lib/utils/backendUrl';

/**
 * Get WebSocket URL for chat
 */
export function getChatWebSocketURL(sessionId: string): string {
	return `${BACKEND_WS}/ws/chat/${sessionId}`;
}
