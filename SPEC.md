# HOLLER

**Harness, Orchestrator, Loom, Ledger, Editor, Revisor**

AI-generated fiction has a specific structural problem: nobody in it wants anything. Characters exist in atmospheric scenes, experience feelings the narrator names for you, and arrive at endings that resolve tensions the story never actually established. The prose can be beautiful. The stories are dead on arrival.

HOLLER is a fiction production pipeline that fixes this. It generates 5,000 to 10,000 word short stories using Claude Opus for structural intelligence and LoRA-fine-tuned Qwen 3.5 models for prose register transformation. The pipeline enforces narrative want at the architectural level: the outliner cannot proceed without a concrete desire, an active obstacle, and consequential stakes. Every scene must change something. Not every thread resolves.

The system divides the fiction problem into two independent sub-problems. Prompts handle story intelligence: conflict structure, forward motion, earned endings, scene function. LoRAs handle prose intelligence: voice, register, sentence-level texture. These are different problems requiring different solutions. Trying to fix prose quality with better prompts is like trying to fix a car's paint job by adjusting the engine timing.

---

## The Problem, Specifically

Run any frontier model through a standard fiction generation prompt. You will get:

- Symmetrical structure (ending mirrors opening, thematic bookends)
- Named emotions ("a deep sadness washed over her," "something shifted")
- Resolution addiction (every paragraph closes its own loop, every thread ties off)
- Uniform sentence length (15-22 words, low variance, the primary AI detection marker)
- Subtext literalization (tell the model the scene is about grief; it writes "grief")

These are not random failures. They are the statistical center of the training distribution. Every technique that improves AI fiction is a form of pulling toward the tails.

HOLLER attacks these failure modes at three levels:

1. **Structural constraints** force the outliner to plan stories with forward motion
2. **Prompt engineering** prevents the drafter from embedding scene objectives as literal prose
3. **LoRA transformation** replaces the drafter's default voice with corpus-derived registers

---

## Three-Layer Narrative Theory

The pipeline's structural intelligence comes from three layers of corpus analysis, ordered from cheapest to most expensive.

### Layer 1: Pacing Profiles

Stylometric features (sentence length, vocabulary richness, syntactic complexity, clause density) plotted as curves across normalized story position (0.0 = opening, 1.0 = ending). Plus velocity: the first derivative, which captures acceleration and deceleration. A story where complexity spikes at 0.3 then decelerates has a different shape from one that builds linearly.

Works cluster by pacing shape. Hemingway's pacing fingerprint (short sentences accelerating toward silence) looks nothing like Woolf's (sentences lengthening as interiority deepens). The outliner receives a target pacing profile and constrains its scene planning to approximate that shape.

All computation, no model calls. Runs on existing stylometric data in seconds.

### Layer 2: Beat Extraction

Claude reads complete corpus works and identifies narrative beats: moments where the reader's understanding of the situation shifts. Not plot summary. Where things change.

Thirteen beat types in two families:

**Kinetic beats** (for stories with active desire/obstacle): CharacterIntroduced, DesireEstablished, ObstacleEncountered, AttemptAndFailure, Reversal, Escalation, Climax, Aftermath.

**Static beats** (for stories driven by intensification without progression): Recognition, Deepening, Recursion, Intensification, Dissolution.

Each beat has two layers: surface (what happens) and epistemic (what the reader understands). In "The Yellow Wallpaper," the surface beat at 82% is "she tears the wallpaper." The epistemic beat is "the reader recognizes the merger of self and symbol is complete." The epistemic layer is where the actual structure lives.

Beat templates are computed per desire type. The findings from 17 works:

- **Being stories** delay their climax to 78% and cluster crisis beats around 58%. The story spends most of its time in recognition and deepening.
- **Knowledge stories** front-load everything and reach climax by 51%. The second half is processing what was learned.
- **Relief stories** center their structure: recognition at 43%, reversal at 50%, aftermath at 76%.

These positions encode real structural differences in how narrative types operate. The outliner receives a beat template and plans scenes to hit the target positions.

### Layer 3: Desire/Obstacle/Stakes

The diagnostic. Every story must declare:

- **Desire**: what the protagonist wants. Concrete and active. "Get the money" not "find peace." "Document the dying language" not "understand herself."
- **Obstacle**: what prevents them. Must be a person, institution, or force doing something. "The village elders refuse to let outsiders hear their sacred words" not "a sense of alienation." Atmospheric conditions and internal feelings are not obstacles.
- **Stakes**: what happens if they fail. Concrete and consequential. Something in the world changes for the worse, not just the character feels bad.
- **Desire type**: Acquisition, Relief, Knowledge, or Being. Determines which beat vocabulary applies.

The desire type is the bridge between Layer 2 and Layer 3. An Acquisition story gets kinetic beats. A Being story gets static beats. You can't plan attempt-and-failure cycles for a protagonist whose desire cannot be satisfied through action.

---

## The Indirection Principle

The single most important finding from the prompt engineering research.

When you tell the outliner "this scene's emotional target is dread," the drafter writes "a sense of dread filled the room." When you tell it "the reader notices the character hasn't said anyone's name yet," the drafter writes specific detail that produces dread without naming it.

This is not a prompting trick. It is the load-bearing architectural principle.

The pipeline enforces indirection at every level:

- The **outliner** plans what the reader UNDERSTANDS at each point, not what the character FEELS. Scene purposes are epistemic ("the reader discovers X is not what it seemed"), not emotional ("establish dread"). Emotional targets describe perceptual experiences ("the reader notices the character hasn't said anyone's name yet"), never named emotions.
- The **drafter** renders what the character PERCEIVES, not what they feel. Emotions are conveyed through physical action and sensory detail. A banned-phrase list catches the most common violations ("the weight of," "something shifted," "she realized," "a sense of").
- The **LoRA** transforms the rendering into the target register's voice. The LoRA was trained on the delta between drafter-voice prose and corpus-author prose, so it shifts texture without touching structure.

Three layers, three different jobs, none of them naming the emotion directly. Show-don't-tell formalized as a pipeline architecture.

---

## HOOT: Corpus to LoRA

HOOT (Harvest, Observe, Organize, Train) is the pre-pipeline. It takes a curated literary corpus and produces everything the runtime needs: register definitions, pacing profiles, beat templates, and trained LoRA adapters. Run once per corpus.

### Step 1: Corpus Ingestion (hoot-corpus)

Rust crate. Ingests plain text, Gutenberg, Standard Ebooks, or raw directories. Paragraph-level chunking with dialogue grouping and CRLF normalization. RON storage on disk. JSON export for Python tools.

Each paragraph gets an ID encoding work name and position: `blood_meridian_0042`. The position suffix drives all downstream ordering.

### Step 2: Stylometric Analysis (hoot_ml/stylometry)

Python module. 32 features per paragraph via spaCy, LexicalRichness, TextDescriptives, and pysyllables:

- Sentence-level: count, mean/median/variance/min/max length
- Vocabulary: TTR, MTLD, Yule's K, hapax ratio, MATTR, HD-D
- Syntactic: mean dependency distance, max parse tree depth, subordination ratio, clauses per sentence
- Punctuation: semicolons, colons, commas, parentheses, questions, exclamations, dashes (all per sentence)
- Rhythm: mean syllables per word, sentence rhythm variance (CV of per-sentence syllable density)
- Readability: Flesch-Kincaid, Coleman-Liau, POS ratios (noun, verb, adj, adv), lexical density

### Step 3: Semantic Embedding (hoot_ml/embedding)

Sentence-transformers MiniLM, 384 dimensions. GPU-accelerated via Colab notebook (47K paragraphs in under a minute on a T4). The embeddings capture what paragraphs are about; the stylometry captures how they sound.

### Step 4: Dual-Axis Clustering (hoot_ml/clustering)

UMAP dimensionality reduction, HDBSCAN clustering, on both axes independently:

- **Semantic axis**: cosine metric, 30d reduction. Clusters paragraphs by content/topic.
- **Stylometric axis**: euclidean metric, 5d reduction on raw (non-PCA) features. Clusters paragraphs by prose shape.

Cross-reference produces register candidates: (semantic cluster, stylometric cluster) pairs where content and style co-occur. Automated register labeling names each register by its distinguishing features (e.g., "academic," "parenthetical," "fragmented-repetitive"). All registers fine-tune Qwen 3.5 27B. An earlier design routed by complexity to 2B/4B/9B; that was abandoned because Together AI serverless LoRA only serves models ≤8B, and the 27B class produced qualitatively better prose on the literary corpus. Production runs on dedicated 2×H100 endpoints with per-register adapters on a unified 27B base.

The clustering engine uses multi-threaded UMAP and HDBSCAN. A parameter sweep script runs UMAP once (expensive), then sweeps HDBSCAN parameters (cheap) across 175+ configurations to find the optimal cluster counts.

### Step 5: Pacing Profiles (hoot_ml/pacing)

Per-work pacing curves: each of four features (sentence length, vocabulary richness, syntactic complexity, clause density) smoothed across normalized position, plus velocity (first derivative). Works cluster by pacing shape.

### Step 6: Beat Extraction (hoot_ml/beats)

Claude CLI (Sonnet) reads complete works and extracts beat sequences as JSON. Parallel execution with configurable workers. Long works (500+ paragraphs) are sampled: 40% start, 20% middle, 40% end. Beat templates computed per desire type by averaging normalized positions across works.

### Step 7: Training Data Synthesis (hoot-synth)

Rust crate. Claude rewrites corpus paragraphs into the drafter's voice (whatever the current drafter prompt produces). Training pairs: [drafter-voice paragraph → original corpus paragraph]. The LoRA learns the delta: how to transform the drafter's default prose into the target register's voice.

Flanking context (preceding and following paragraphs) is included so the LoRA learns to edit in context, not in isolation.

### Step 8: LoRA Training (hoot-lora)

Rust crate. Together AI fine-tuning API client. One LoRA adapter per register, all on Qwen 3.5 27B. File upload, job submission, polling with timeout. Inference runs on dedicated 2×H100 endpoints (serverless multi-LoRA is limited to ≤8B models on Together). Endpoint names carry an 8-char hash suffix and must be addressed via the `name` field, not `model`.

### Step 9: Validation (hoot-validate)

Rust crate. Pangram + GPTZero AI detection. Multi-detector aggregation (different training data = different failure modes = diagnostic signal). Calibration sweep infrastructure.

---

## HOLLER: Outlining to Story

The runtime pipeline. Eight stages, sequential, resumable from any point.

### Stage 1: Outlining

The Loom fans out N premise candidates at elevated temperature (0.9). Opus selects. The selected premise is developed into a full StoryMap: characters, scenes, threads, motifs, beats.

The outliner prompt enforces:
- **Narrative schema**: desire, obstacle, stakes, desire_type (non-negotiable)
- **Scene rules**: every scene changes the situation materially; no scene exists only for atmosphere
- **Thread rules**: not every thread resolves; at least one stays open
- **Structure rules**: no symmetrical bookends unless the mirroring reveals change
- **Indirection**: scene purposes describe what the reader learns; emotional targets describe perceptual experiences, never named emotions

Optional constraints (when available from HOOT):
- **Pacing profile**: sentence length and complexity targets at each normalized position
- **Beat template**: target positions for each beat type, derived from the desire type

### Stage 2: Story Map Validation

Confirms the StoryMap exists and is well-formed. Transition gate only.

### Stage 3: Drafting

Scene-by-scene, paragraph-by-paragraph. Each paragraph gets its own API call with:

- Story-level context (title, premise, characters, registers)
- Scene-level context (summary, purpose, emotional target, characters present, threads, motifs)
- Register-specific writing skill (loaded from Ledger)
- Scene-craft skill
- Continuity bridge: last paragraph of previous scene, framed as "the reader has already read this" (not "don't repeat this," which causes paraphrasing)
- Paragraph delta: what is concretely different after this paragraph

The drafter prompt includes:
- **Banned phrases**: "the weight of," "something shifted," "silence hung between them," "she realized," "couldn't help but," "a sense of," "the world seemed to," "not X; Y" constructions, lists of three, "in that moment"
- **Sentence-length variance**: range from 3 words to 40+; uniform length is the primary AI detection marker
- **Indirection**: emotions conveyed through physical action and sensory detail, never named
- **No paragraph-level resolution**: paragraphs can end mid-thought; a paragraph is not a miniature story

Dialogue uses the Dialoom sub-module: Qwen 3.5 2B generates candidate lines per character, Opus selects.

### Stage 4: Revision

Register-routed LoRA passes via Together AI. Each paragraph is routed by register tag to the appropriate LoRA adapter. The Loom generates N candidate rewrites (2-5 depending on model size). Opus selects the best candidate (may keep the original if no improvement).

Coherency check every 5 paragraphs: Opus reads the last 5 revised paragraphs as a block, validates flow, foreshadowing preservation, and register consistency against the StoryMap. Failed paragraphs are rolled back and re-revised.

### Stage 5: Test Reader

Fresh model instances with no pipeline context read the complete story. Structured feedback in two tiers:

**Tier 1, Story-level** (no paragraph indices):
- Is there a desire driving the plot?
- Does each scene create forward motion?
- Is the ending earned by what precedes it?
- Do characters act from their own motivations?
- Does the story cohere?

**Tier 2, Passage-level** (with paragraph indices):
- Prose quality: sentences that fail on their own terms
- Register consistency: unintentional shifts in diction
- Unclear referents
- Unearned beats

Minimum issue count: 3 story-level + 3 passage-level. Forces past the politeness barrier. A review with zero criticisms is a failed review.

Diagnostic questions replace generic emotional response:
- At what point did you stop caring what happened next?
- At what point were you most uncertain about the outcome?
- Which character's motivation was least clear?
- Which scene could be removed without the story collapsing?

Anti-flattening directives: unusual register, unconventional structure, and distinctive voice are features. Do not suggest smoothing, simplifying, or normalizing.

### Stage 6: Targeted Revision

Max 2 loops on flagged paragraphs only. Structural issues get Opus rewrites from scratch. Prose issues get re-run through LoRA passes. Targeted coherency check on revised paragraphs and their neighbors.

After 2 loops, the story ships. Diminishing returns.

### Stage 7: Blind Review

The disposable ending cut: the Orchestrator silently removes the final N paragraphs (default 3) before this stage. The author model never knows they will be cut. This prevents the model's wrapping-up instinct from leaking into the actual final scenes.

Five scored dimensions (1-10): voice, coherence, desire, landing, memorability.

AI-signal check with specific markers: uniform sentence length, named emotions, every paragraph resolving its own tension, diction that could belong to any story.

The drop test: "If you read this in a literary magazine without knowing its origin, would you finish it? Would you remember it a week later? What would you remember?"

Score-based rejection: if the average of dimensional scores falls below 5.0, the story is rejected even if the model said "approved." This catches the polite-pass bias.

---

## Prompt Engineering Research

The prompts were rewritten based on findings from 8+ sources (academic and practitioner). Key results:

**Negative constraints outperform positive instructions.** A banned-phrase list in the drafter ("the weight of," "something shifted," etc.) measurably reduces AI tells. Telling the model what NOT to do works better than describing what you want. Source: Record Crash, Panickssery.

**Indirection prevents subtext literalization.** Describing scene objectives causes models to embed them literally. Effects, not intentions. Mechanics, not names. This is the single highest-impact change. Source: Wales, LessWrong creative writing community.

**"Reader already knows" framing prevents repetition.** Instead of "don't repeat what was established" (which causes paraphrasing), treat prior content as given premises: "The reader has this information. Use it; don't explain it."

**Minimum issue counts force useful feedback.** Without them, the test reader produces diplomatic generalities. With them, it produces specific observations. Source: LLM Review (Kujur et al., 2025).

**Diagnostic questions outperform evaluative ones.** "Where did energy drop?" produces an observation. "What could be improved?" produces a platitude.

**Sentence-length variance is the primary AI detection marker.** AI prose clusters at 15-22 words per sentence with low standard deviation. Human literary prose has genuine short sentences (3-5 words) and genuine long ones (40+). Source: UCC stylometry study, Nature stylometric comparison.

**Temperature variance in Loom candidates prevents convergence to the mean.** Running candidates at 0.7, 0.9, and 1.1 ensures at least one wild option in the pool.

---

## Module Reference

### H: Harness

API abstraction and logging. Every model interaction flows through here. Claude API client, Together AI client (chat format for LoRA serverless), Claude CLI client (Max billing). Per-call JSONL logging with full request/response. Rate limiting via tokio::sync::Semaphore. Retry with exponential backoff.

### O: Orchestrator

Pipeline state machine. 8 stages with transition guards. Chunk state tracking per paragraph (Drafted → Revised → EditorFlagged → ReRevised → Final → Disposable). Disposable ending mechanism. Resume from any stage via Ledger inspection. Recovery state persistence.

### L: Loom

Fan-out/select. N parallel generation calls, Opus selects the best. Dialoom sub-module for turn-by-turn dialogue generation. The Loom is the creative mechanism: it produces diversity that the selector can choose from.

### L: Ledger

File-based state with AsyncMutex write lock. Atomic writes (write-to-tmp-then-rename). StoryMap, ParagraphRecord, Version history in RON. Plain text export for reader passes. The single source of truth.

### E: Editor

Test reader + targeted revision. Multi-instance blind reading with structured two-tier feedback. Anti-flattening enforcement. Feedback aggregation by severity and cross-reader agreement.

### R: Revisor

LoRA-powered prose transformation. Register routing. Loom-based candidate generation via Together AI. Coherency checks at configurable intervals. Stylometric profile comparison.

---

## Codebase

### Rust (6 workspace members)

| Crate | Purpose | Tests |
|-------|---------|-------|
| holler-core | Runtime pipeline: harness, ledger, loom, orchestrator, drafting, revision, editor | 180 |
| holler-common | Shared pre-pipeline types, RON config | 15 |
| holler-corpus | Text ingestion, chunking, JSON export | 16 |
| holler-synth | Claude rewriting for training pairs | 10 |
| holler-lora | Together AI fine-tuning client | 12 |
| holler-validate | Detection runner, calibration | 6 |

### Python (6 modules in holler_ml/)

| Module | Purpose | Tests |
|--------|---------|-------|
| stylometry | 32-feature paragraph analyzer | ~25 |
| embedding | Sentence-transformer vectors | ~5 |
| clustering | Dual-axis UMAP+HDBSCAN, register discovery | ~25 |
| pacing | Pacing curves, velocity, shape clustering | 32 |
| beats | Beat extraction via Claude CLI, template computation | 22 |
| detection | Pangram + GPTZero clients | ~5 |

**Total: 239 Rust tests, ~130 Python tests.**

### Notebooks

`notebooks/holler_embed_corpus.ipynb`: Colab notebook for GPU-accelerated embedding. 47K paragraphs in under a minute on a T4.

---

## Contest Compliance

Every API call is logged in full: prompt, response, parameters, timestamps, token counts, model ID. The log file and the source code constitute the submission. No human-written prose enters the text at any point. No post-generation editing. The pipeline is the craft. The operator curates the corpus and configures the pipeline; the operator does not write prose.
