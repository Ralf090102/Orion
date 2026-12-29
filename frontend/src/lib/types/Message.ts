import type { InferenceProvider } from "@huggingface/inference";
import type { MessageUpdate } from "./MessageUpdate";
import type { Timestamps } from "./Timestamps";
import type { v4 } from "uuid";

export type ChatSource = {
	index: number;
	citation: string;
	content?: string;
	score?: number;
	title?: string | null;
	source_file?: string | null;
	page?: number | null;
};

// What an answer rests on: passages of the documents, an attached file, or neither and why
export type Grounding = "documents" | "attachment" | "failed" | "empty" | "none" | "off";

export type Message = Partial<Timestamps> & {
	from: "user" | "assistant" | "system";
	id: ReturnType<typeof v4>;
	content: string;
	updates?: MessageUpdate[];

	// RAG sources actually retrieved for this message, sent by the backend
	// over the "sources" WebSocket event. Always reflects what was really
	// retrieved -- independent of whether the LLM's own text includes a
	// [N] citation marker for it.
	sources?: ChatSource[];
	// Set by the backend, not taken from the text. Answers from before v2 have none.
	grounding?: Grounding;

	// Optional server or client-side reasoning content (<think> blocks)
	reasoning?: string;
	score?: -1 | 0 | 1;
	/**
	 * Either contains the base64 encoded image data
	 * or the hash of the file stored on the server
	 **/
	files?: MessageFile[];
	interrupted?: boolean;

	// The answer this is on the server, once it has started. Only for answers of this visit.
	requestId?: string;
	// The user stopped this answer. The content is what was written before.
	stopped?: boolean;
	// Why this answer failed. The content is what was written before.
	error?: string;

	// Router metadata when using llm-router
	routerMetadata?: {
		route: string;
		model: string;
		provider?: InferenceProvider;
	};

	// needed for conversation trees
	ancestors?: Message["id"][];

	// goes one level deep
	children?: Message["id"][];
};

export type MessageFile = {
	type: "hash" | "base64";
	name: string;
	value: string;
	mime: string;
};
