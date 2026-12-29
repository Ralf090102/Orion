<script lang="ts">
	import { invoke, isTauri } from "@tauri-apps/api/core";
	import { getReadiness } from "$lib/stores/readiness.svelte";
	import CopyToClipBoardBtn from "../CopyToClipBoardBtn.svelte";
	import CarbonWarning from "~icons/carbon/warning";

	/** What keeps Orion from answering, above the box. Nothing when all is well. */
	let { onretry }: { onretry: () => void } = $props();

	let ready = $derived(getReadiness());
	let command = $derived(`ollama pull ${ready?.model_name}`);

	async function openLogs() {
		await invoke("open_folder", { path: await invoke<string>("get_logs_dir") });
	}
</script>

{#snippet warning(content: import("svelte").Snippet)}
	<!-- Two boxes, since the inner one is transparent in the dark, and the chat lies behind it -->
	<div class="mb-2 w-full rounded-xl dark:bg-gray-900">
		<div
			class="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-900 dark:border-amber-800 dark:bg-amber-900/20 dark:text-amber-200"
		>
			<CarbonWarning class="mt-0.5 size-4 flex-shrink-0 text-amber-600 dark:text-amber-400" />
			<div class="flex min-w-0 flex-1 flex-wrap items-center gap-x-3 gap-y-1.5">
				{@render content()}
			</div>
		</div>
	</div>
{/snippet}

{#snippet button(text: string, onclick: () => void)}
	<button
		type="button"
		class="rounded-lg border border-amber-300 bg-white px-2.5 py-0.5 font-medium hover:bg-amber-100 dark:border-amber-700 dark:bg-transparent dark:hover:bg-amber-900/40"
		{onclick}
	>
		{text}
	</button>
{/snippet}

{#snippet off()}
	<p>Ollama isn't running. Start it and try again.</p>
	{@render button("Try again", onretry)}
{/snippet}

{#snippet missing()}
	<p class="min-w-0 break-words">
		The model {ready?.model_name} isn't installed. Run:
		<code class="rounded bg-amber-100 px-1 dark:bg-amber-900/50">{command}</code>
		<CopyToClipBoardBtn
			value={command}
			classNames="inline-flex rounded p-1 align-middle hover:bg-amber-100 dark:hover:bg-amber-900/50"
			iconClassNames="size-3.5"
		/>
	</p>
	{@render button("Try again", onretry)}
{/snippet}

{#snippet failed()}
	<p class="min-w-0 break-words">
		{ready?.models === "no_reranker"
			? "Your documents are searched without the reranker, so answers may use the wrong passages."
			: "Your documents can't be searched, so answers don't use them."}
		{ready?.models_error}
	</p>
	{#if isTauri()}
		{@render button("Open logs", openLogs)}
	{/if}
{/snippet}

<div role="status">
	{#if ready?.ollama === "off"}
		{@render warning(off)}
	{:else if ready?.model === "missing"}
		{@render warning(missing)}
	{/if}
	{#if ready?.models === "failed" || ready?.models === "no_reranker"}
		{@render warning(failed)}
	{:else if ready?.models === "loading"}
		<p class="mb-2 px-1 text-sm text-gray-500 dark:text-gray-400">Getting ready…</p>
	{/if}
</div>
