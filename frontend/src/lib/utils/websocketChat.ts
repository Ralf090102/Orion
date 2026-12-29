/**
 * WebSocket chat client for Orion backend
 * Connects to FastAPI WebSocket endpoint at /ws/chat/{session_id}
 */

import type { ChatSource, Grounding } from "$lib/types/Message";

export interface WebSocketChatOptions {
	sessionId: string;
	// Each belongs to the answer with this request id. The questions of a socket start in the order they were sent.
	onStarted?: (requestId: string) => void;
	onMessage: (content: string, requestId: string) => void;
	onSources?: (sources: ChatSource[], requestId: string) => void;
	onGrounding?: (grounding: Grounding, requestId: string) => void;
	onDone?: (requestId: string, stopped: boolean) => void;
	// Without a request id, the server didn't take the question. The code says why, if it is about Ollama.
	onError?: (error: string, requestId?: string, code?: "ollama_off" | "model_missing" | number) => void;
	onConnect?: () => void;
	onDisconnect?: () => void;
	onTitleGenerated?: (title: string) => void;
	backendUrl?: string;
}

export class WebSocketChat {
	private ws: WebSocket | null = null;
	private options: WebSocketChatOptions;
	private reconnectAttempts = 0;
	private maxReconnectAttempts = 3;
	private reconnectDelay = 1000;
	private shouldReconnect = true;

	constructor(options: WebSocketChatOptions) {
		this.options = options;
	}

	connect() {
		const wsUrl = this.options.backendUrl || import.meta.env.VITE_BACKEND_WS || (typeof window !== 'undefined' ? `${window.location.protocol === 'https:' ? 'wss' : 'ws'}://${window.location.hostname}:8000` : 'ws://localhost:8000');
		const url = `${wsUrl}/ws/chat/${this.options.sessionId}`;

		// Reset reconnection flag when explicitly connecting
		this.shouldReconnect = true;

		try {
			this.ws = new WebSocket(url);

			this.ws.onopen = () => {
				console.log('WebSocket connected');
				this.reconnectAttempts = 0;
				this.options.onConnect?.();
			};

			this.ws.onmessage = (event) => {
				try {
					const data = JSON.parse(event.data);
					
					// Handle different message types from backend
					if (data.type === 'token') {
						// Streaming content token by token
						this.options.onMessage(data.content || '', data.request_id);
					} else if (data.type === 'started') {
						this.options.onStarted?.(data.request_id);
					} else if (data.type === 'done') {
						// Generation complete, or stopped
						this.options.onDone?.(data.request_id, data.data?.stopped === true);
					} else if (data.type === 'error') {
						// Error from backend. No "done" follows it.
						this.options.onError?.(data.content || 'Unknown error', data.request_id ?? undefined, data.data?.code);
					} else if (data.type === 'connected') {
						// Connection acknowledged
						console.log('[WebSocket] Connected to server');
					} else if (data.type === 'sources') {
						// RAG sources actually retrieved for this response
						const sources = data.data?.sources;
						if (Array.isArray(sources)) {
							this.options.onSources?.(sources, data.request_id);
						}
					} else if (data.type === 'metadata') {
						if (data.data?.grounding) {
							this.options.onGrounding?.(data.data.grounding, data.request_id);
						}
					} else if (data.type === 'title') {
						// Session title generated - notify parent to update sidebar
						console.log('[WebSocket] Session title generated:', data.content);
						this.options.onTitleGenerated?.(data.content);
					} else if (data.type === 'pong') {
						// Pong response to ping
					} else {
						console.warn('[WebSocket] Unknown message type:', data.type);
					}
				} catch (err) {
					console.error('Failed to parse WebSocket message:', err, event.data);
					this.options.onError?.('Failed to parse server response');
				}
			};

			this.ws.onerror = (event) => {
				console.error('WebSocket error:', event);
				this.options.onError?.('WebSocket connection error');
			};

			this.ws.onclose = (event) => {
				console.log('WebSocket closed', event.code, event.reason);
				this.options.onDisconnect?.();

				// Only attempt to reconnect if shouldReconnect flag is true
				if (this.shouldReconnect && this.reconnectAttempts < this.maxReconnectAttempts) {
					this.reconnectAttempts++;
					console.log(`Reconnecting in ${this.reconnectDelay}ms (attempt ${this.reconnectAttempts})`);
					setTimeout(() => this.shouldReconnect && this.connect(), this.reconnectDelay);
					this.reconnectDelay *= 2; // Exponential backoff
				}
			};
		} catch (err) {
			console.error('Failed to create WebSocket:', err);
			this.options.onError?.('Failed to create WebSocket connection');
		}
	}

	sendMessage(message: string, files?: File[] | { type: string; value: string; mime: string; name: string }[], options?: {
		voice_mode?: boolean;
		disable_rag?: boolean;
		input_type?: 'text' | 'voice';
		rag_mode?: string;
		include_sources?: boolean;
		temperature?: number;
	}) {
		if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
			console.error('[WebSocket] Not connected, readyState:', this.ws?.readyState);
			this.options.onError?.('Not connected to server');
			return;
		}

		try {
			const payload = {
				type: 'message',
				content: message,
				data: {
					files: files || [],
					// No 'auto' fallback here -- omit rag_mode entirely unless a
					// caller explicitly wants to override it (e.g. voice mode
					// forcing 'never'). backend/websockets/chat.py's
					// handle_user_message() already does
					// `options.get("rag_mode") or self.config.rag.generation.rag_trigger_mode`,
					// so leaving this out lets the server's own RAG Trigger Mode
					// setting (Settings -> RAG Pipeline) govern regular text chat.
					// Forcing a default in here would silently shadow that
					// setting on every single message, which is exactly what
					// happened before this fix.
					...(options?.rag_mode !== undefined && { rag_mode: options.rag_mode }),
					include_sources: options?.include_sources ?? true,
					voice_mode: options?.voice_mode ?? false,
					disable_rag: options?.disable_rag ?? false,
					input_type: options?.input_type ?? 'text',
					...(options?.temperature !== undefined && { temperature: options.temperature }),
				}
			};
			
			console.log('[WebSocket] Sending:', payload);
			this.ws.send(JSON.stringify(payload));
		} catch (err) {
			console.error('[WebSocket] Failed to send message:', err);
			this.options.onError?.('Failed to send message');
		}
	}

	/** End the answer of this chat, whoever asked for it. */
	stop() {
		if (this.isConnected()) {
			this.ws?.send(JSON.stringify({ type: 'stop' }));
		}
	}

	disconnect() {
		// Prevent any reconnection attempts
		this.shouldReconnect = false;
		this.reconnectAttempts = this.maxReconnectAttempts;
		
		if (this.ws) {
			// The page may show another chat already when the socket reports its end
			this.ws.onmessage = this.ws.onerror = this.ws.onclose = null;
			this.ws.close();
			this.ws = null;
		}
	}

	isConnected(): boolean {
		return this.ws !== null && this.ws.readyState === WebSocket.OPEN;
	}
}
