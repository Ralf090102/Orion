<script lang="ts">
	import CarbonDocument from "~icons/carbon/document";
	import CarbonTrashCan from "~icons/carbon/trash-can";
	import CarbonWarning from "~icons/carbon/warning";

	import Modal from "$lib/components/Modal.svelte";
	import { api, APIError, type StoredDocument } from "$lib/api";

	interface Props {
		/** Counts the changes made elsewhere on the page. The list is loaded again with each. */
		changes?: number;
	}

	let { changes = 0 }: Props = $props();

	let documents = $state<StoredDocument[] | null>(null);
	let loadError = $state<string | null>(null);
	let removeError = $state<string | null>(null);
	let search = $state("");
	let toRemove = $state<StoredDocument | null>(null);
	let removing = $state<string | null>(null);

	let found = $derived.by(() => {
		const words = search.trim().toLowerCase();
		return (documents ?? []).filter((d) => `${d.folder}\\${d.name}`.toLowerCase().includes(words));
	});
	let hasSearch = $derived((documents?.length ?? 0) > 10);

	function reason(err: unknown): string {
		if (err instanceof APIError && err.status === 0) return "Orion doesn't answer. It may still be starting.";
		return err instanceof Error ? err.message : "unknown error";
	}

	let lastLoad = 0;

	async function load() {
		const thisLoad = ++lastLoad;
		try {
			const loaded = await api.documents.list();
			if (thisLoad !== lastLoad) return;
			documents = loaded;
			loadError = null;
			if (loaded.length <= 10) search = "";
		} catch (err) {
			if (thisLoad !== lastLoad) return;
			console.error("Failed to load documents:", err);
			documents = null;
			loadError = reason(err);
		}
	}

	$effect(() => {
		void changes;
		removeError = null;
		void load();
	});

	function tryAgain() {
		loadError = null;
		void load();
	}

	async function remove(document: StoredDocument) {
		toRemove = null;
		removeError = null;
		removing = document.id;
		try {
			await api.documents.delete(document.id);
		} catch (err) {
			// 404: it is gone already, which the new list shows
			if (!(err instanceof APIError && err.status === 404)) {
				console.error("Failed to remove a document:", err);
				removeError = `${document.name} was not removed: ${reason(err)}`;
			}
		}
		await load();
		removing = null;
	}

	function day(time: string | null): string {
		return time ? new Date(time).toLocaleDateString(undefined, { dateStyle: "medium" }) : "";
	}
</script>

<section
	class="rounded-xl border border-gray-200 bg-white p-6 dark:border-gray-700 dark:bg-gray-800"
	aria-labelledby="your-documents"
>
	<div class="mb-4 flex flex-wrap items-center justify-between gap-3">
		<h2 id="your-documents" class="text-lg font-semibold text-gray-900 dark:text-gray-100">
			Your documents
			{#if documents?.length}
				<span class="ml-1 text-sm font-normal text-gray-500 dark:text-gray-400">{documents.length}</span>
			{/if}
		</h2>
		{#if hasSearch}
			<input
				type="search"
				bind:value={search}
				placeholder="Search by name or folder"
				aria-label="Search your documents"
				class="w-full rounded-lg border border-gray-300 bg-white px-3 py-1.5 text-sm text-gray-900 focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20 sm:w-64 dark:border-gray-600 dark:bg-gray-700 dark:text-gray-100"
			/>
		{/if}
	</div>

	{#if removeError}
		<p role="alert" class="mb-3 text-sm text-red-600 dark:text-red-400">{removeError}</p>
	{/if}

	{#if loadError}
		<div
			role="alert"
			class="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-red-200 bg-red-50 p-4 dark:border-red-800 dark:bg-red-900/20"
		>
			<p class="flex items-start gap-2 text-sm text-red-800 dark:text-red-300">
				<CarbonWarning class="mt-0.5 size-4 flex-shrink-0" />
				{loadError}
			</p>
			<button
				type="button"
				onclick={tryAgain}
				class="rounded-lg border border-gray-300 bg-white px-3 py-1.5 text-sm text-gray-700 hover:bg-gray-50 dark:border-gray-600 dark:bg-gray-700 dark:text-gray-300 dark:hover:bg-gray-600"
			>
				Try again
			</button>
		</div>
	{:else if documents === null}
		<div class="space-y-2" role="status" aria-label="Loading your documents">
			{#each [1, 2, 3] as row (row)}
				<div class="h-14 animate-pulse rounded-lg bg-gray-100 dark:bg-gray-700/50"></div>
			{/each}
		</div>
	{:else if documents.length === 0}
		<div
			class="rounded-lg border border-gray-200 bg-gray-50 p-8 text-center dark:border-gray-700 dark:bg-gray-800/50"
		>
			<CarbonDocument class="mx-auto size-12 text-gray-400 dark:text-gray-500" />
			<p class="mt-2 text-sm text-gray-600 dark:text-gray-400">No documents yet</p>
		</div>
	{:else if found.length === 0}
		<p class="py-8 text-center text-sm text-gray-600 dark:text-gray-400">
			No document matches “{search.trim()}”
		</p>
	{:else}
		<ul
			class={[
				"divide-y divide-gray-200 rounded-lg border border-gray-200 dark:divide-gray-700 dark:border-gray-700",
				hasSearch && "scrollbar-custom max-h-[28rem] overflow-y-auto",
			]}
		>
			{#each found as document (document.id)}
				<li class={["flex items-center gap-4 px-4 py-2.5", removing === document.id && "opacity-50"]}>
					<div class="min-w-0 flex-1">
						<p class="flex items-center gap-2 text-sm font-medium text-gray-900 dark:text-gray-100">
							<span class="truncate" title={document.name}>{document.name}</span>
							{#if document.on_disk === false}
								<span
									class="flex-shrink-0 rounded-full bg-amber-100 px-2 py-0.5 text-xs font-medium text-amber-800 dark:bg-amber-900/30 dark:text-amber-300"
								>
									File not found
								</span>
							{/if}
						</p>
						<!-- Written from the right, a long path is cut at its beginning. Its end says more. -->
						<p
							dir="rtl"
							class="truncate text-left text-xs text-gray-500 dark:text-gray-400"
							title={document.folder}
						>
							<bdi dir="ltr">{document.folder}</bdi>
						</p>
					</div>
					<div class="flex-shrink-0 text-right text-xs text-gray-500 dark:text-gray-400">
						<p>{document.passages} {document.passages === 1 ? "passage" : "passages"}</p>
						<p>{day(document.ingested_at)}</p>
					</div>
					<button
						type="button"
						onclick={() => (toRemove = document)}
						disabled={removing !== null}
						aria-label={`Remove ${document.name}`}
						title="Remove from Orion"
						class="flex-shrink-0 rounded p-1.5 text-gray-400 hover:text-red-600 disabled:opacity-50 dark:text-gray-500 dark:hover:text-red-400"
					>
						<CarbonTrashCan class="size-4" />
					</button>
				</li>
			{/each}
		</ul>
	{/if}
</section>

{#if toRemove}
	{@const document = toRemove}
	<Modal onclose={() => (toRemove = null)} width="w-[90dvw] md:w-[480px]">
		<div class="flex w-full flex-col gap-5 p-6">
			<h2 class="break-words text-xl font-semibold text-gray-800 dark:text-gray-200">
				Remove {document.name} from Orion?
			</h2>
			<p class="text-sm text-gray-600 dark:text-gray-400">
				The file on your disk stays. It comes back if you ingest its folder again.
			</p>
			<div class="flex items-center justify-end gap-2">
				<button
					type="button"
					class="rounded-xl border border-gray-300 bg-white px-3 py-1.5 text-sm font-medium text-gray-900 shadow hover:bg-gray-50 dark:border-gray-700 dark:bg-gray-700 dark:text-gray-100 dark:hover:bg-gray-600"
					onclick={() => (toRemove = null)}
				>
					Cancel
				</button>
				<button
					type="button"
					class="rounded-xl border border-red-600 bg-red-600 px-3 py-1.5 text-sm font-semibold text-white hover:bg-red-700 dark:border-red-500 dark:bg-red-500 dark:hover:bg-red-600"
					onclick={() => remove(document)}
				>
					Remove
				</button>
			</div>
		</div>
	</Modal>
{/if}
