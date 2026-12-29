/** What an answer needs, and whether it is there: the search models, Ollama and its model. */
import { BACKEND_URL } from "$lib/utils/backendUrl";

/** ReadyResponse in backend/models/ingestion.py */
interface Readiness {
	models: "loading" | "ready" | "no_reranker" | "failed";
	models_error: string | null;
	ollama: "running" | "off";
	model: "installed" | "missing" | null;
	model_name: string;
}

let readiness = $state<Readiness | undefined>();
let connected = $state(true);

/** Undefined until the first answer, and while the backend can't be reached. */
export function getReadiness(): Readiness | undefined {
	return readiness;
}

export function isBackendConnected(): boolean {
	return connected;
}

/** Ask now. Tells whether a question would be taken, as far as Ollama is concerned. */
export async function askReadiness(): Promise<boolean> {
	try {
		const response = await fetch(`${BACKEND_URL}/api/ready`, { signal: AbortSignal.timeout(4000) });
		if (!response.ok) throw new Error(response.statusText);
		readiness = await response.json();
		connected = true;
	} catch {
		readiness = undefined;
		connected = false;
	}
	// Without the backend, sending the question says what is wrong
	return !readiness || readiness.model === "installed";
}

/** The backend refused a question. What it said counts at once, until it is asked again. */
export function noteRefusal(code: string) {
	if (readiness) {
		readiness =
			code === "ollama_off"
				? { ...readiness, ollama: "off", model: null }
				: { ...readiness, ollama: "running", model: "missing" };
	}
}

/** Ask every few seconds, so that a message goes away by itself. Returns how to end that. */
export function watchReadiness(): () => void {
	let next: ReturnType<typeof setTimeout>;
	let ended = false;
	async function ask() {
		await askReadiness();
		if (!ended) next = setTimeout(ask, 5000);
	}
	ask();
	return () => {
		ended = true;
		clearTimeout(next);
	};
}
