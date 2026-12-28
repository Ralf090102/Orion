/**
 * Auto-detects backend URL from the current window hostname.
 *
 * Priority:
 *  1. VITE_BACKEND_URL / VITE_BACKEND_WS env var (explicit override)
 *  2. Tauri desktop app detection -> 127.0.0.1:8000 (backend managed by Tauri)
 *  3. window.location.hostname + :8000  (works on localhost AND any remote VM
 *     without changing .env — the same build just works everywhere)
 *  4. PUBLIC_BACKEND_URL / PUBLIC_BACKEND_WS (SSR fallback from SvelteKit)
 *  5. localhost:8000 fallback (final SSR fallback)
 */
import { invoke, isTauri } from '@tauri-apps/api/core';

// Get PUBLIC_ vars for SSR (these are set by SvelteKit from .env)
const PUBLIC_BACKEND_URL = import.meta.env.PUBLIC_BACKEND_URL as string | undefined;
const PUBLIC_BACKEND_WS = import.meta.env.PUBLIC_BACKEND_WS as string | undefined;

function detectUrl(): { http: string; ws: string } {
	const envHttp = import.meta.env.VITE_BACKEND_URL as string | undefined;
	const envWs = import.meta.env.VITE_BACKEND_WS as string | undefined;

	// Priority 1: Explicit VITE_ overrides
	if (envHttp && envWs) {
		return { http: envHttp, ws: envWs };
	}

	// Priority 2: Check if running in Tauri (desktop app)
	//
	// `'__TAURI__' in window` (the old check here) only works if
	// `app.withGlobalTauri` is set in tauri.conf.json -- it isn't, so that
	// check was always false and this branch never ran in production. The
	// packaged app fell through to priority 3 instead, deriving the backend
	// URL from the *page's own* hostname (`tauri.localhost`) rather than
	// where the sidecar backend actually listens, breaking every fetch.
	// `isTauri()` from @tauri-apps/api/core is the version-proof way to
	// detect Tauri context regardless of that config flag.
	if (typeof window !== 'undefined' && isTauri()) {
		// The backend is managed by Tauri. Not "localhost": that is also ::1, where Orion
		// doesn't listen and another program might.
		return {
			http: envHttp || 'http://127.0.0.1:8000',
			ws: envWs || 'ws://127.0.0.1:8000',
		};
	}

	// Priority 3: Auto-detect from window.location (browser client-side)
	if (typeof window !== 'undefined') {
		const { protocol, hostname } = window.location;
		const wsProto = protocol === 'https:' ? 'wss' : 'ws';
		return {
			http: envHttp || `${protocol}//${hostname}:8000`,
			ws: envWs || `${wsProto}://${hostname}:8000`,
		};
	}

	// Priority 4 & 5: SSR fallback - use PUBLIC_ vars or localhost
	return {
		http: envHttp || PUBLIC_BACKEND_URL || 'http://localhost:8000',
		ws: envWs || PUBLIC_BACKEND_WS || 'ws://localhost:8000',
	};
}

const { http, ws } = detectUrl();

export const BACKEND_URL = http;
export const BACKEND_WS = ws;

/** What the desktop shell knows about its own backend process (backend.rs, ServiceState). */
export interface ServiceState {
	state: 'starting' | 'running' | 'stopped' | 'ended';
	code?: number | null;
	port: number;
}

/** In a browser there is no shell to ask; undefined then, and the page just tries. */
export async function getServiceState(): Promise<ServiceState | undefined> {
	return isTauri() ? await invoke<ServiceState>('get_service_state') : undefined;
}
