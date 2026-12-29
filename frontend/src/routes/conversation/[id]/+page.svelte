<script lang="ts">
	import ChatWindow from "$lib/components/chat/ChatWindow.svelte";
	import { pendingMessage } from "$lib/stores/pendingMessage";
	import { onDestroy, untrack } from "svelte";
	import { page } from "$app/state";
	import { error } from "$lib/stores/errors";
	import { askReadiness, noteRefusal } from "$lib/stores/readiness.svelte";
	import { findCurrentModel } from "$lib/utils/models";
	import type { Message, MessageFile } from "$lib/types/Message";
	import file2base64 from "$lib/utils/file2base64";
	import { browser } from "$app/environment";
	import "katex/dist/katex.min.css";
	import { loading } from "$lib/stores/loading.js";
	import { WebSocketChat } from "$lib/utils/websocketChat";
	import titleUpdate from "$lib/stores/titleUpdate";
	
	// Voice mode imports
	import { convoModeState } from "$lib/stores/conversationMode.svelte";
	import { 
		getVoiceModeController,
		stopVoiceModeController,
		type VoiceModeController,
	} from "$lib/utils/voiceMode";

	let { data = $bindable() } = $props();

	import { BACKEND_URL, BACKEND_WS } from '$lib/utils/backendUrl';
	
	let messages = $state<Message[]>([]);
	// The answer that is being written here. One at a time: the box is blocked meanwhile.
	let current = $state<Message["id"] | null>(null);
	// The chat answers a question from an earlier visit or another window
	let stillAnswering = $state(false);
	let answering = $derived(current !== null || stillAnswering);

	// The question in the box
	let draft = $state("");
	let files: File[] = $state([]);

	let conversations = $state(data.conversations);
	let wsChat: WebSocketChat | null = null;

	let notTakenYet: Message["id"][] = []; // answers the server hasn't started, oldest first
	let askedFiles: File[] = []; // of the last question
	let questionsAsked = 0;
	let nextLoad: ReturnType<typeof setTimeout> | undefined;
	let loadWhenDone = false;
	let retrying = false;

	// A stopped answer without a word leaves no bubble
	let shownMessages = $derived(messages.filter((m) => !m.stopped || m.content));
	
	// Voice mode controller
	let voiceModeController: VoiceModeController | null = null;
	let voiceModeEnabled = $derived(convoModeState.enabled);

	$effect(() => {
		conversations = data.conversations;
	});
	
	// Watch voice mode state and start/stop controller
	$effect(() => {
		if (!browser) return;
		
		const sessionId = page.params.id;
		if (!sessionId) return;
		
		if (voiceModeEnabled && !voiceModeController) {
			// Start voice mode
			console.log('[VoiceMode] Starting voice mode controller');
			voiceModeController = getVoiceModeController({
				conversationId: sessionId,
				webSocketChat: wsChat,
				onTranscription: (text) => {
					console.log('[VoiceMode] Transcription received:', text);
				},
				onMessageSent: (userText) => {
					// The controller sends it
					askedFiles = [];
					addQuestion(userText);
				},
				onError: (errorMsg) => {
					console.error('[VoiceMode] Error:', errorMsg);
					$error = errorMsg;
				},
				onStatusChange: (status) => {
					console.log('[VoiceMode] Status changed:', status);
				},
			});
			
			voiceModeController.start().catch((err) => {
				console.error('[VoiceMode] Failed to start:', err);
				$error = 'Failed to start voice mode: ' + (err.message || 'Unknown error');
			});
		} else if (!voiceModeEnabled && voiceModeController) {
			// Stop voice mode
			console.log('[VoiceMode] Stopping voice mode controller');
			voiceModeController.stop();
			voiceModeController = null;
		}
	});
	
	// Keep voice mode controller updated with WebSocket reference
	$effect(() => {
		if (voiceModeController && wsChat) {
			voiceModeController.setWebSocket(wsChat);
		}
	});

	// UUID generation — crypto.randomUUID() only works in secure contexts (HTTPS/localhost)
	function generateId(): string {
		if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
			return crypto.randomUUID();
		}
		return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, (c) => {
			const r = (Math.random() * 16) | 0;
			return (c === 'x' ? r : (r & 0x3) | 0x8).toString(16);
		});
	}

	// Simple message structure for local use
	function createMessage(from: 'user' | 'assistant', content: string, msgFiles?: MessageFile[]): Message {
		return {
			id: generateId(),
			from,
			content,
			files: msgFiles,
			createdAt: new Date(),
			updatedAt: new Date(),
			children: [],
			ancestors: [],
		} as Message;
	}

	// Load the chat as the server has it. While it answers a question that wasn't asked here, ask again.
	async function loadMessages(): Promise<void> {
		clearTimeout(nextLoad);
		if (current) {
			loadWhenDone = true;
			return;
		}
		const sessionId = page.params.id;
		const askedBefore = questionsAsked;
		try {
			const response = await fetch(`${BACKEND_URL}/api/chat/sessions/${sessionId}`);
			if (!response.ok) {
				throw new Error('Failed to load session');
			}
			const chat = await response.json();

			if (page.params.id !== sessionId) return;
			if (questionsAsked !== askedBefore) return loadMessages();

			if (!stillAnswering || !chat.answering) {
				messages = chat.messages.map((msg: any): Message => ({
					id: generateId(),
					from: msg.role === 'user' ? 'user' : 'assistant',
					content: msg.content,
					createdAt: new Date(msg.timestamp),
					updatedAt: new Date(msg.timestamp),
					sources: msg.sources?.length ? msg.sources : undefined,
					grounding: msg.grounding ?? undefined,
					stopped: msg.stopped,
					error: msg.error ?? undefined,
				}));
			}
			stillAnswering = chat.answering;
			if (stillAnswering) {
				nextLoad = setTimeout(loadMessages, 2000);
			}
		} catch (err) {
			if (page.params.id !== sessionId) return;
			console.error('Failed to load messages:', err);
			$error = 'Failed to load conversation';
			stillAnswering = false; // unknown. It is loaded again when the connection is back.
		}
	}

	// ===== One answer =====

	/** Show a question and the empty bubble of its answer. */
	function addQuestion(text: string): Message["id"] {
		const answer = createMessage('assistant', '');
		messages = [...messages, createMessage('user', text), answer];
		current = answer.id;
		notTakenYet.push(answer.id);
		questionsAsked++;
		return answer.id;
	}

	function change(id: Message["id"] | undefined, changes: Partial<Message>) {
		messages = messages.map((m) => (m.id === id ? { ...m, ...changes, updatedAt: new Date() } : m));
	}

	/** Undefined for an answer that isn't shown here (any more): what belongs to it is ignored. */
	function answerOf(requestId: string): Message | undefined {
		return messages.find((m) => m.requestId === requestId);
	}

	/** The box is free again, however the answer ended. */
	function endCurrent() {
		const answer = messages.find((m) => m.id === current);
		current = null;

		if (voiceModeController) {
			voiceModeController.onResponseComplete();
			// It now waits until the answer has been read out. This one won't be.
			if (!answer?.content.trim() || answer.stopped) {
				voiceModeController.onTTSComplete();
			}
		}
		if (loadWhenDone) {
			loadWhenDone = false;
			loadMessages();
		}
	}

	/** The server didn't take the newest question: it goes back into the box. */
	function giveBack() {
		const id = notTakenYet.pop();
		const index = messages.findIndex((m) => m.id === id);
		if (index < 1) return;

		draft = [messages[index - 1].content, draft].filter(Boolean).join('\n');
		files = [...askedFiles, ...files];
		messages = [...messages.slice(0, index - 1), ...messages.slice(index + 1)];
		if (id === current) endCurrent();
		loadMessages(); // it may be answering another window
	}

	// ===== The connection =====

	function openChat(sessionId: string) {
		wsChat?.disconnect();
		clearTimeout(nextLoad);
		messages = [];
		files = [];
		current = null;
		stillAnswering = false;
		notTakenYet = [];
		loadWhenDone = false;

		// From the home page, which made this chat for it
		let firstQuestion = $pendingMessage;
		$pendingMessage = undefined;

		const loaded = loadMessages();
		let connectedBefore = false;

		const socket = new WebSocketChat({
			sessionId,
			backendUrl: BACKEND_WS,
			onStarted: (requestId) => change(notTakenYet.shift(), { requestId }),
			onMessage: (content, requestId) => {
				const answer = answerOf(requestId);
				if (answer) change(answer.id, { content: answer.content + content });
			},
			onSources: (sources, requestId) => change(answerOf(requestId)?.id, { sources }),
			onGrounding: (grounding, requestId) => change(answerOf(requestId)?.id, { grounding }),
			onDone: (requestId, stopped) => {
				const answer = answerOf(requestId);
				if (!answer) {
					loadMessages(); // it was asked for elsewhere, and stopped here
					return;
				}
				if (stopped) change(answer.id, { stopped });
				if (answer.id === current) endCurrent();
			},
			onError: (text, requestId, code) => {
				console.error('[WebSocket] Error:', text);
				const answer = requestId ? answerOf(requestId) : undefined;
				if (answer) {
					change(answer.id, { error: text });
					if (answer.id === current) endCurrent();
				} else {
					if (typeof code === 'string') noteRefusal(code); // said above the box
					else $error = text;
					giveBack();
				}
			},
			onTitleGenerated: (title) => {
				// Update sidebar via titleUpdate store
				$titleUpdate = { convId: sessionId, title };
			},
			onConnect: async () => {
				if (connectedBefore) loadMessages();
				connectedBefore = true;

				await loaded;
				if (firstQuestion && wsChat === socket) {
					const { content, files: attached } = firstQuestion;
					firstQuestion = undefined;
					ask(content, attached ?? []);
				}
			},
			onDisconnect: () => {
				// The server goes on with what it has taken, and it is loaded when the connection is back
				giveBack();
				if (current) endCurrent();
			},
		});
		wsChat = socket;
		socket.connect();
	}

	// Reload messages and reconnect WebSocket when session ID changes
	$effect(() => {
		const sessionId = page.params.id;
		if (browser && sessionId) untrack(() => openChat(sessionId));
	});

	// For the buttons outside this page
	$effect(() => {
		$loading = answering;
	});

	onDestroy(() => {
		// Leaving doesn't stop an answer
		clearTimeout(nextLoad);
		wsChat?.disconnect();
		$loading = false;
		
		// Cleanup voice mode controller
		if (voiceModeController) {
			voiceModeController.stop();
			voiceModeController = null;
		}
		stopVoiceModeController();
	});

	// ===== What the user does =====

	async function ask(question: string, attached: File[]): Promise<void> {
		if (!question || !wsChat || answering) return;
		const socket = wsChat;
		const id = addQuestion(question);
		askedFiles = attached;

		try {
			const base64Files = await Promise.all(
				attached.map(async (file) => ({
					type: "base64" as const,
					value: await file2base64(file),
					mime: file.type,
					name: file.name,
				}))
			);
			if (wsChat !== socket) return; // left meanwhile
			if (current !== id) {
				giveBack(); // stopped before it was sent
				return;
			}
			if (base64Files.length) {
				change(messages[messages.findIndex((m) => m.id === id) - 1].id, { files: base64Files });
			}
			// No rag_mode here: the server's RAG Trigger Mode (Settings -> RAG Pipeline) decides for text
			// chat. convoModeState.settings.disableRAG is voice mode's own toggle.
			socket.sendMessage(question, base64Files);
		} catch (err) {
			console.error('[Ask] Error:', err);
			$error = "The attached files can't be read";
			giveBack();
		}
	}

	function onMessage(content: string) {
		const attached = files;
		files = [];
		ask(content, attached);
	}

	function stopGeneration() {
		wsChat?.stop();
		if (current) {
			change(current, { stopped: true });
			endCurrent();
		}
		stillAnswering = false; // what was written comes with the server's "done", or with the next load
	}

	function handleKeydown(event: KeyboardEvent) {
		// Stop generation on ESC key when loading
		if (event.key === "Escape" && answering) {
			event.preventDefault();
			stopGeneration();
		}
	}

	/** Ask the last question again, or its edited text. It goes away with everything after it. */
	async function onRetry(payload: { id: Message["id"]; content?: string }) {
		const question = [...messages].reverse().find((m) => m.from === 'user');
		if (!question || answering || retrying) return;
		const attached = question.files?.length ? askedFiles : [];
		const socket = wsChat;

		retrying = true;
		try {
			if (!(await askReadiness())) {
				// The answer that is there stays. A changed question isn't lost.
				if (payload.content) draft = [payload.content, draft].filter(Boolean).join('\n');
				return;
			}
			const response = await fetch(
				`${BACKEND_URL}/api/chat/sessions/${page.params.id}/messages/last`,
				{ method: 'DELETE' }
			);
			if (!response.ok) {
				throw new Error((await response.json()).detail);
			}
			if (wsChat !== socket) return; // left meanwhile
			await loadMessages();
			await ask(payload.content || question.content, attached);
		} catch (err) {
			console.error('[Retry] Error:', err);
			$error = 'Failed to retry message';
			loadMessages();
		} finally {
			retrying = false;
		}
	}

	async function onShowAlternateMsg(payload: { id: Message["id"] }) {
		// Alternate messages not supported in simple version
		console.log('Alternate messages not supported yet');
	}

	let title = $derived.by(() => {
		const rawTitle = conversations.find((conv) => conv.id === page.params.id)?.title ?? '';
		return rawTitle ? rawTitle.charAt(0).toUpperCase() + rawTitle.slice(1) : 'Chat';
	});

	let currentModel = $derived(findCurrentModel(data.models, data.oldModels, data.model));
</script>

<svelte:window onkeydown={handleKeydown} />

<svelte:head>
	<title>{title}</title>
</svelte:head>

<ChatWindow
	loading={answering}
	pending={answering}
	{stillAnswering}
	messages={shownMessages}
	messagesAlternatives={[]}
	shared={false}
	preprompt={data.preprompt}
	bind:files
	bind:draft
	onmessage={onMessage}
	onretry={onRetry}
	onshowAlternateMsg={onShowAlternateMsg}
	onstop={stopGeneration}
	models={data.models}
	{currentModel}
/>
