<script lang="ts">
	import { onMount, type Snippet } from "svelte";
	import CarbonSave from "~icons/carbon/save";
	import CarbonReset from "~icons/carbon/reset";
	import CarbonWarning from "~icons/carbon/warning";

	import { BACKEND_URL } from '$lib/utils/backendUrl';

	const sections = [
		{ id: 'embedding', label: 'Embedding' },
		{ id: 'chunking', label: 'Chunking' },
		{ id: 'retrieval', label: 'Retrieval' },
		{ id: 'reranker', label: 'Reranker' },
		{ id: 'generation', label: 'Generation' },
		{ id: 'vectorstore', label: 'Vector Store' },
		{ id: 'gpu', label: 'GPU' }
	];

	// One group of values for each section
	type Settings = Record<string, Record<string, any>>;

	let settings = $state<Settings | null>(null);
	let inUse = $state.raw<Settings>({}); // what the backend has, for when a save fails
	let locked = $state<string[]>([]); // such as "retrieval.default_k"
	let notice = $state<string | null>(null);
	let gpuFound = $state(false);

	let saved = $state<string | null>(null); // what is said about the last save, for a few seconds
	let savedTimer: ReturnType<typeof setTimeout> | undefined;
	let loading = $state(false);
	let error = $state<string | null>(null);
	let activeSection = $state('embedding');

	onMount(loadSettings);

	function show(answer: any) {
		inUse = Object.fromEntries(sections.map(({ id }) => [id, answer[id]]));
		settings = structuredClone(inUse);
		locked = answer.locked;
	}

	async function request(path: string, options?: RequestInit) {
		const response = await fetch(`${BACKEND_URL}${path}`, options);
		if (response.ok) return response.json();

		const { detail } = await response.json().catch(() => ({ detail: null }));
		if (response.status >= 500 && settings) {
			settings = structuredClone(inUse);
		}
		if (Array.isArray(detail)) {
			// Values out of their range: [{ loc: ["body", "retrieval", "default_k"], msg }]
			throw new Error(detail.map(({ loc, msg }) => `${loc.slice(1).join('.')}: ${msg}`).join('. '));
		}
		throw new Error(detail || response.statusText);
	}

	async function run(work: () => Promise<void>) {
		loading = true;
		error = null;
		saved = null;
		try {
			await work();
		} catch (err) {
			error = err instanceof Error ? err.message : String(err);
			console.error('Settings:', err);
		} finally {
			loading = false;
		}
	}

	function sayItIsSaved(warnings: string[] = []) {
		saved = ['Settings saved successfully.', ...warnings].join(' ');
		clearTimeout(savedTimer);
		savedTimer = setTimeout(() => {
			saved = null;
		}, warnings.length ? 8000 : 3000);
	}

	async function loadSettings() {
		await run(async () => {
			const answer = await request('/api/settings');
			show(answer);
			notice = answer.notice;
		});
		const health = await fetch(`${BACKEND_URL}/health`).then((r) => r.json()).catch(() => null);
		gpuFound = !!health?.gpu_available;
	}

	async function saveSettings() {
		await run(async () => {
			const result = await request('/api/settings', {
				method: 'PUT',
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify(settings),
			});
			show(result.settings);
			sayItIsSaved(result.warnings);
		});
	}

	async function resetToDefaults() {
		if (!confirm('Are you sure you want to reset all settings to defaults? This action cannot be undone.')) {
			return;
		}
		await run(async () => {
			const result = await request('/api/settings/reset', { method: 'POST' });
			show(result.settings);
			sayItIsSaved();
		});
	}

	const LABEL = "mb-2 block text-sm font-medium text-gray-700 dark:text-gray-300";
	const INPUT =
		"w-full rounded-lg border border-gray-300 bg-white px-4 py-2 text-gray-900 focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20 dark:border-gray-600 dark:bg-gray-700 dark:text-gray-100 read-only:bg-gray-100 read-only:text-gray-500 disabled:cursor-not-allowed disabled:bg-gray-100 disabled:text-gray-500 dark:read-only:bg-gray-800 dark:read-only:text-gray-400 dark:disabled:bg-gray-800 dark:disabled:text-gray-400";
</script>

<svelte:head>
	<title>RAG Settings - Orion</title>
</svelte:head>

{#snippet hintFor(name: string, hint?: string)}
	{#if locked.includes(name)}
		<p class="mt-1 text-xs text-amber-700 dark:text-amber-400">Set by an environment variable</p>
	{:else if hint}
		<p class="mt-1 text-xs text-gray-500">{hint}</p>
	{/if}
{/snippet}

{#snippet field(values: Record<string, any>, category: string, name: string, label: string, options: { min?: number; max?: number; step?: number; hint?: string; placeholder?: string; readonly?: boolean } = {})}
	{@const { hint, ...attributes } = options}
	<div>
		<label for="{category}-{name}" class={LABEL}>{label}</label>
		{#if typeof inUse[category][name] === 'number'}
			<input
				type="number"
				id="{category}-{name}"
				bind:value={values[name]}
				disabled={locked.includes(`${category}.${name}`)}
				{...attributes}
				class={INPUT}
			/>
		{:else}
			<input
				type="text"
				id="{category}-{name}"
				bind:value={values[name]}
				disabled={!options.readonly && locked.includes(`${category}.${name}`)}
				{...attributes}
				class={INPUT}
			/>
		{/if}
		{@render hintFor(`${category}.${name}`, hint)}
	</div>
{/snippet}

{#snippet choice(values: Record<string, any>, category: string, name: string, label: string, options: Record<string, string>, hint?: string)}
	<div>
		<label for="{category}-{name}" class={LABEL}>{label}</label>
		<select
			id="{category}-{name}"
			bind:value={values[name]}
			disabled={locked.includes(`${category}.${name}`)}
			class={INPUT}
		>
			{#each Object.entries(options) as [value, text]}
				<option {value}>{text}</option>
			{/each}
		</select>
		{@render hintFor(`${category}.${name}`, hint)}
	</div>
{/snippet}

{#snippet toggle(values: Record<string, any>, category: string, name: string, label: string, hint?: string)}
	<div>
		<label class="flex items-center gap-2 cursor-pointer has-disabled:cursor-not-allowed has-disabled:opacity-60">
			<input
				type="checkbox"
				id="{category}-{name}"
				bind:checked={values[name]}
				disabled={locked.includes(`${category}.${name}`)}
				class="size-4 rounded border-gray-300 text-blue-600 focus:ring-2 focus:ring-blue-500/20"
			/>
			<span class="text-sm font-medium text-gray-700 dark:text-gray-300">{label}</span>
		</label>
		{@render hintFor(`${category}.${name}`, hint)}
	</div>
{/snippet}

{#snippet section(title: string, content: Snippet)}
	<section class="rounded-xl border border-gray-200 bg-white p-6 dark:border-gray-700 dark:bg-gray-800">
		<h2 class="mb-4 text-lg font-semibold text-gray-900 dark:text-gray-100">{title}</h2>
		<div class="flex flex-col gap-4">
			{@render content()}
		</div>
	</section>
{/snippet}

<div class="flex h-full flex-col gap-y-6 overflow-y-auto px-5 py-8 sm:px-8">
	<div>
		<h1 class="text-2xl font-bold">RAG Pipeline Settings</h1>
		<p class="text-sm text-gray-600 dark:text-gray-400 mt-1">
			Configure the Retrieval-Augmented Generation system
		</p>
	</div>

	<!-- Warning Banner -->
	<div class="rounded-lg border border-amber-200 bg-amber-50 p-4 dark:border-amber-800 dark:bg-amber-900/20">
		<div class="flex items-start gap-3">
			<CarbonWarning class="size-5 text-amber-600 dark:text-amber-400 flex-shrink-0 mt-0.5" />
			<div class="flex-1">
				<h3 class="font-semibold text-amber-900 dark:text-amber-200 text-sm">
					⚠️ Advanced Configuration
				</h3>
				<p class="text-sm text-amber-800 dark:text-amber-300 mt-1">
					Do not modify these settings unless you understand their impact. Incorrect configuration may break the RAG pipeline and affect retrieval quality.
				</p>
			</div>
		</div>
	</div>

	{#if notice}
		<div role="status" class="flex items-start gap-3 rounded-lg border border-blue-200 bg-blue-50 p-4 text-sm text-blue-900 dark:border-blue-800 dark:bg-blue-900/20 dark:text-blue-200">
			<p class="min-w-0 flex-1 break-words">{notice}</p>
			<button type="button" aria-label="Close" onclick={() => (notice = null)} class="hover:opacity-70">×</button>
		</div>
	{/if}

	<!-- Navigation Tabs -->
	<div class="sticky top-0 z-10 -mx-5 sm:-mx-8 px-5 sm:px-8 bg-gray-50 dark:bg-gray-900 border-b border-gray-200 dark:border-gray-700 py-3">
		<div class="flex gap-2 overflow-x-auto scrollbar-custom pb-1">
			{#each sections as { id, label }}
				<button
					type="button"
					onclick={() => (activeSection = id)}
					class="px-4 py-2 rounded-lg text-sm font-medium whitespace-nowrap transition-colors {activeSection === id 
						? 'bg-blue-600 text-white dark:bg-blue-500' 
						: 'bg-white text-gray-700 hover:bg-gray-100 dark:bg-gray-800 dark:text-gray-300 dark:hover:bg-gray-700'}"
				>
					{label}
				</button>
			{/each}
		</div>
	</div>

	{#snippet problem(title: string)}
		<div role="alert" class="flex items-start gap-3 rounded-lg border border-red-200 bg-red-50 p-4 dark:border-red-800 dark:bg-red-900/20">
			<CarbonWarning class="size-5 text-red-600 dark:text-red-400 flex-shrink-0 mt-0.5" />
			<div class="min-w-0 flex-1">
				<h3 class="font-semibold text-red-900 dark:text-red-200 text-sm">{title}</h3>
				<p class="text-sm text-red-800 dark:text-red-300 mt-1 break-words">{error}</p>
			</div>
		</div>
	{/snippet}

	{#if !settings}
		{#if error}
			{@render problem("The settings couldn't be loaded")}
			<button
				type="button"
				onclick={loadSettings}
				class="self-start rounded-lg bg-blue-600 px-6 py-2 text-sm font-medium text-white hover:bg-blue-700 dark:bg-blue-500 dark:hover:bg-blue-600"
			>
				Try again
			</button>
		{:else}
			<p class="py-12 text-center text-sm text-gray-600 dark:text-gray-400">Loading settings...</p>
		{/if}
	{:else}
	{@const { embedding, chunking, retrieval, reranker, generation, vectorstore, gpu } = settings}
	<!-- The backend checks the values, those of the other tabs too -->
	<form novalidate onsubmit={(e) => { e.preventDefault(); saveSettings(); }} class="flex flex-col gap-6">
		{#if activeSection === 'embedding'}
			{#snippet content()}
				{@render field(embedding, 'embedding', 'model', 'Model', { readonly: true, hint: 'Changing it needs a new index' })}
				<div class="grid grid-cols-1 sm:grid-cols-3 gap-4">
					{@render field(embedding, 'embedding', 'batch_size', 'Batch Size', { min: 1, max: 256 })}
					{@render field(embedding, 'embedding', 'timeout', 'Timeout (seconds)', { min: 10 })}
					<div class="flex items-center">
						{@render toggle(embedding, 'embedding', 'cache_embeddings', 'Cache Embeddings')}
					</div>
				</div>
			{/snippet}
			{@render section('Embedding', content)}
		{:else if activeSection === 'chunking'}
			{#snippet content()}
				{@render choice(chunking, 'chunking', 'strategy', 'Strategy', { recursive: 'Recursive', semantic: 'Semantic', smart: 'Smart' }, 'Method for splitting documents into chunks')}
				<div class="grid grid-cols-2 sm:grid-cols-4 gap-4">
					{@render field(chunking, 'chunking', 'chunk_size', 'Chunk Size', { min: 100, max: 2048 })}
					{@render field(chunking, 'chunking', 'chunk_overlap', 'Chunk Overlap', { min: 0, max: 512 })}
					{@render field(chunking, 'chunking', 'max_chunk_size', 'Max Chunk Size', { min: 100, max: 4096 })}
					{@render field(chunking, 'chunking', 'min_chunk_size', 'Min Chunk Size', { min: 50, max: 1024 })}
				</div>
			{/snippet}
			{@render section('Chunking', content)}
		{:else if activeSection === 'retrieval'}
			{#snippet content()}
				<div class="grid grid-cols-2 sm:grid-cols-4 gap-4">
					{@render field(retrieval, 'retrieval', 'default_k', 'Default K', { min: 1, max: 50, hint: 'Documents to retrieve' })}
					{@render field(retrieval, 'retrieval', 'mmr_fetch_k', 'Candidates', { min: 1, max: 200, hint: 'Passages the reranker picks from' })}
					{@render field(retrieval, 'retrieval', 'max_k', 'Max K', { min: 1, max: 100, hint: 'The most that Default K can be' })}
					{@render field(retrieval, 'retrieval', 'similarity_threshold', 'Similarity Threshold', { min: 0, max: 1, step: 0.01 })}
				</div>
				<div class="flex flex-wrap gap-4">
					{@render toggle(retrieval, 'retrieval', 'enable_reranking', 'Enable Reranking', "Without it, Orion can hardly tell when your documents don't answer a question")}
					{@render toggle(retrieval, 'retrieval', 'enable_hybrid_search', 'Enable Hybrid Search')}
					{@render toggle(retrieval, 'retrieval', 'enable_mmr', 'Enable MMR')}
				</div>
				{#if retrieval.enable_hybrid_search}
					<div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
						{@render field(retrieval, 'retrieval', 'semantic_weight', 'Semantic Weight', { min: 0, max: 1, step: 0.1 })}
						{@render field(retrieval, 'retrieval', 'keyword_weight', 'Keyword Weight', { min: 0, max: 1, step: 0.1 })}
					</div>
				{/if}
				{#if retrieval.enable_mmr}
					<div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
						{@render field(retrieval, 'retrieval', 'mmr_diversity_bias', 'MMR Diversity Bias', { min: 0, max: 1, step: 0.1 })}
						{@render field(retrieval, 'retrieval', 'mmr_threshold', 'MMR Threshold', { min: 0, max: 1, step: 0.01 })}
					</div>
				{/if}
			{/snippet}
			{@render section('Retrieval', content)}
		{:else if activeSection === 'reranker'}
			{#snippet content()}
				{@render field(reranker, 'reranker', 'model', 'Model', { hint: 'Cross-encoder model for reranking' })}
				<div class="grid grid-cols-2 sm:grid-cols-4 gap-4">
					{@render field(reranker, 'reranker', 'batch_size', 'Batch Size', { min: 1, max: 128 })}
					{@render field(reranker, 'reranker', 'timeout', 'Timeout (seconds)', { min: 10 })}
					{@render field(reranker, 'reranker', 'top_k', 'Top K', { min: 1, max: 50 })}
					{@render field(reranker, 'reranker', 'score_threshold', 'Score Threshold', { step: 0.1, hint: 'A logit, about -11 to 11' })}
				</div>
			{/snippet}
			{@render section('Reranker', content)}
		{:else if activeSection === 'generation'}
			{#snippet content()}
				<div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
					{@render choice(generation, 'generation', 'mode', 'Mode', { rag: 'RAG', chat: 'Chat' })}
					{@render field(generation, 'generation', 'citation_format', 'Citation Format')}
				</div>
				<div class="flex flex-wrap gap-4">
					{@render toggle(generation, 'generation', 'enable_citations', 'Enable Citations')}
					{@render toggle(generation, 'generation', 'validate_citations', 'Validate Citations')}
					{@render toggle(generation, 'generation', 'expand_citations', 'Expand Citations')}
					{@render toggle(generation, 'generation', 'enable_rag_augmentation', 'Enable RAG Augmentation')}
				</div>
				<div class="grid grid-cols-2 sm:grid-cols-4 gap-4">
					{@render field(generation, 'generation', 'max_context_chunks', 'Max Context Chunks', { min: 1, max: 20 })}
					{@render field(generation, 'generation', 'max_history_messages', 'Max History Messages', { min: 1, max: 50 })}
					{@render field(generation, 'generation', 'max_total_tokens', 'Max Total Tokens', { min: 512, max: 32768, step: 512 })}
					{@render field(generation, 'generation', 'reserve_tokens_for_response', 'Reserve Tokens', { min: 128, max: 4096, step: 128 })}
				</div>
				{@render choice(generation, 'generation', 'rag_trigger_mode', 'RAG Trigger Mode', { always: 'Always', auto: 'Auto', manual: 'Manual', never: 'Never' })}
			{/snippet}
			{@render section('Generation', content)}
		{:else if activeSection === 'vectorstore'}
			{#snippet content()}
				<div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
					{@render field(vectorstore, 'vectorstore', 'collection_name', 'Collection Name')}
					{@render field(vectorstore, 'vectorstore', 'persist_directory', 'Persist Directory', { readonly: true, hint: 'The folder of the index' })}
				</div>
				<div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
					{@render choice(vectorstore, 'vectorstore', 'distance_metric', 'Distance Metric', { cosine: 'Cosine', l2: 'L2 (Euclidean)', ip: 'Inner Product' }, 'Counts after "Clear Knowledge Base", when the documents are ingested again')}
					{@render field(vectorstore, 'vectorstore', 'batch_size', 'Batch Size', { min: 1, max: 256 })}
				</div>
			{/snippet}
			{@render section('Vector Store', content)}
		{:else if activeSection === 'gpu'}
			{#snippet content()}
				<div class="flex flex-wrap gap-4">
					{@render toggle(gpu, 'gpu', 'enabled', 'Enable GPU', gpuFound ? 'This computer has a GPU that Orion can use' : undefined)}
					{@render toggle(gpu, 'gpu', 'auto_detect', 'Auto Detect')}
					{@render toggle(gpu, 'gpu', 'fallback_to_cpu', 'Fallback to CPU')}
				</div>
				{@render field(gpu, 'gpu', 'preferred_device', 'Preferred Device', { placeholder: 'auto, cpu, cuda:0, etc.', hint: 'Device identifier (auto, cpu, cuda:0, etc.)' })}
			{/snippet}
			{@render section('GPU Acceleration', content)}
		{/if}

		{#if error}
			{@render problem("Not saved")}
		{:else if saved}
			<div role="status" class="rounded-lg border border-green-200 bg-green-50 p-4 text-sm text-green-800 dark:border-green-800 dark:bg-green-900/20 dark:text-green-400 flex items-center gap-2">
				<CarbonSave class="size-4 flex-shrink-0" />
				{saved}
			</div>
		{/if}

		<!-- Action Buttons -->
		<div class="flex items-center justify-between border-t border-gray-200 pt-6 dark:border-gray-700">
			<button
				type="button"
				onclick={resetToDefaults}
				disabled={loading}
				class="flex items-center gap-2 rounded-lg border border-gray-300 bg-white px-4 py-2 text-sm font-medium text-gray-700 hover:bg-gray-50 disabled:opacity-50 dark:border-gray-600 dark:bg-gray-700 dark:text-gray-300 dark:hover:bg-gray-600"
			>
				<CarbonReset class="size-4" />
				Reset to Defaults
			</button>

			<button
				type="submit"
				disabled={loading}
				class="flex items-center gap-2 rounded-lg bg-blue-600 px-6 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:opacity-50 dark:bg-blue-500 dark:hover:bg-blue-600"
			>
				<CarbonSave class="size-4" />
				{loading ? 'Saving...' : 'Save Settings'}
			</button>
		</div>
	</form>
	{/if}
</div>
