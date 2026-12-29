<script module lang="ts">
	/** The server's report of one ingest */
	export interface IngestStats {
		added: number;
		replaced: number;
		failed: number;
		unsupported: number;
		failures: Array<{ file: string; reason: string }>;
		total_chunks: number;
		processing_time: number;
	}
</script>

<script lang="ts">
	import CarbonCheckmark from "~icons/carbon/checkmark";
	import CarbonWarning from "~icons/carbon/warning";

	interface Props {
		/** What was ingested. The failed files are shown relative to it. */
		path: string;
		message: string;
		/** null if the ingest ended before it had a report */
		stats: IngestStats | null;
		showPath?: boolean;
	}

	let { path, message, stats, showPath = true }: Props = $props();

	const FIRST = 10;
	let showAll = $state(false);

	let failures = $derived(stats?.failures ?? []);
	let shown = $derived(showAll ? failures : failures.slice(0, FIRST));
	let tone = $derived.by((): "green" | "amber" | "red" => {
		if (!stats) return "red";
		if (stats.added + stats.replaced === 0) return stats.failed ? "red" : "amber";
		return stats.failed ? "amber" : "green";
	});

	const TONES = {
		green: {
			box: "border-green-200 bg-green-50 dark:border-green-800 dark:bg-green-900/20",
			text: "text-green-800 dark:text-green-300",
		},
		amber: {
			box: "border-amber-200 bg-amber-50 dark:border-amber-800 dark:bg-amber-900/20",
			text: "text-amber-900 dark:text-amber-300",
		},
		red: {
			box: "border-red-200 bg-red-50 dark:border-red-800 dark:bg-red-900/20",
			text: "text-red-800 dark:text-red-300",
		},
	};

	function shortName(file: string): string {
		const plain = (text: string) => text.replaceAll("\\", "/").toLowerCase();
		const folder = plain(path).replace(/\/+$/, "") + "/";
		return plain(file).startsWith(folder) ? file.slice(folder.length) : (file.split(/[\\/]/).pop() ?? file);
	}
</script>

<div role={tone === "red" ? "alert" : "status"} class={["rounded-lg border p-3 text-sm", TONES[tone].box, TONES[tone].text]}>
	<div class="flex items-start gap-2">
		{#if tone === "green"}
			<CarbonCheckmark class="mt-0.5 size-4 flex-shrink-0" />
		{:else}
			<CarbonWarning class="mt-0.5 size-4 flex-shrink-0" />
		{/if}
		<div class="min-w-0 flex-1">
			<p class="font-medium">{message}</p>
			{#if showPath}
				<p class="break-words text-xs opacity-80">{path}</p>
			{/if}
		</div>
		{#if stats?.total_chunks}
			<p class="flex-shrink-0 text-xs opacity-80">
				{stats.total_chunks}
				{stats.total_chunks === 1 ? "passage" : "passages"}, {stats.processing_time.toFixed(1)} s
			</p>
		{/if}
	</div>

	{#if failures.length > 0}
		<ul class="mt-2 space-y-1 border-t border-inherit pt-2 text-xs" aria-label="Failed files">
			{#each shown as failure (failure.file)}
				<li class="flex flex-wrap justify-between gap-x-4">
					<span class="min-w-0 break-words font-medium" title={failure.file}>{shortName(failure.file)}</span>
					<span class="min-w-0 break-words opacity-90">{failure.reason}</span>
				</li>
			{/each}
		</ul>
		{#if failures.length > FIRST}
			<button
				type="button"
				onclick={() => (showAll = !showAll)}
				aria-expanded={showAll}
				class="mt-2 text-xs font-medium underline underline-offset-2 hover:no-underline"
			>
				{showAll ? "Show fewer" : `Show all ${failures.length}`}
			</button>
		{/if}
	{/if}
</div>
