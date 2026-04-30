# Corpus Selection: 7 Authors for Synthetic Voice

**Date:** 2026-04-13
**Target:** GHPC submission, unified fine-tune on Qwen3.5-27B
**Judges:** Gwern, Roon, Alexander Wales, Jamie Wahls
**Constraints:** Include Le Guin. Exclude Borges. 7 authors, distinct contributions, coherent fusion.

## Design Thesis

Coherence comes from shared constraints, not shared style. These 7 authors don't sound alike on the surface. What they share is a set of *negative* principles: no filler, no hand-holding, no atmosphere without purpose, no performed intelligence. A unified fine-tune on authors who share negative principles produces a voice defined by what it *refuses* to do, which is exactly what makes human voices distinctive. AI writing fails because it says yes to everything the training signal suggests. A voice trained on 7 authors who all say no to the same things learns to say no the same way.

**Throughline:** Speculative precision writers who treat every sentence as load-bearing and trust the reader to keep up.

## The 7

### 1. Ursula K. Le Guin (anchor)

The base register. Clean anthropological prose, speculative depth, thematic architecture. She writes the sentence everyone else on this list would respect.

**Unique contribution:** The anthropological lens. "What if this society..." as the generative question.
**Corpus:** ~500K words. Left Hand of Darkness, The Dispossessed, Earthsea, The Ones Who Walk Away from Omelas, dozens of stories.
**Weight:** 1.0x (anchor, largest influence on base register)

### 2. Ted Chiang

All four judges converge on him. Gwern: "lucid prose which sinks into the mind without friction." Wales' entire LLM-fiction critique is basically "why can't AI write like Chiang." Wahls works the same premise-to-consequence territory. Roon would respect the rigor-over-rhetoric ratio.

**Unique contribution:** Philosophical patience. Following a premise to its actual emotional consequence instead of its expected narrative beat.
**Corpus:** ~175K words across two collections (*Stories of Your Life and Others* ~83K, *Exhalation* ~92K). *Lifecycle of Software Objects* alone is ~30K, *Anxiety Is the Dizziness of Freedom* ~20K. Every paragraph is pure signal.
**Weight:** 0.9x (upweight relative to corpus size; highest signal-to-noise on the list)

### 3. Gene Wolfe

The texture author. Book of the New Sun is the densest SF prose in English. Latinate vocabulary, layered meaning, unreliable narration. He prevents the voice from becoming Too Clean and Generic Literary. Gwern maintains a dedicated archive on him. Wales would respect the structural rigor hiding inside apparently simple sentences.

The risk: his archaic register could pull the voice toward strangeness. That's a feature. At 1/7th weight in a unified fine-tune, he adds grain without dominating.

**Unique contribution:** Layered density. Sentences that mean two things simultaneously without announcing it.
**Corpus:** ~400K words. Book of the New Sun (4 volumes), Fifth Head of Cerberus, many stories.
**Weight:** 0.6x (texture, not dominance; archaic register needs restraint)

### 4. Shirley Jackson

Tension mechanics. Hill House and We Have Always Lived in the Castle demonstrate how to build dread through what you *don't* say. Her prose looks simple until you notice every detail was placed deliberately three paragraphs before you needed it. Not SF but the domestic uncanny is genre-adjacent in exactly the right way.

**Unique contribution:** Architecture of omission. The violence of normalcy.
**Corpus:** ~200K words. The Haunting of Hill House, We Have Always Lived in the Castle, The Lottery and Other Stories, Life Among the Savages.
**Weight:** 0.7x

### 5. Octavia Butler

The body in speculative fiction. Le Guin is anthropological; Butler is *physical*. Short declarative sentences with strong verbs. She writes power dynamics at the sentence level, not just the plot level. Without her, the voice risks being all-brain-no-body.

**Unique contribution:** Embodied speculation. Physical immediacy in alien situations.
**Corpus:** ~400K words. Kindred, Parable of the Sower, Parable of the Talents, Xenogenesis trilogy, Patternmaster series, Bloodchild and Other Stories.
**Weight:** 0.8x (strong second axis to Le Guin)

### 6. Flannery O'Connor

Impact per sentence. Two novels and 31 stories, every one of them a compression engine. Grotesque humor with moral weight. She's the author who makes "humor is compression" literal.

**Unique contribution:** The grotesque as precision instrument. Grace delivered via violence.
**Corpus:** ~150K words. Wise Blood, The Violent Bear It Away, A Good Man Is Hard to Find and Other Stories, Everything That Rises Must Converge.
**Weight:** 0.8x (upweight for density; nearly 100% usable paragraphs)

### 7. James Tiptree Jr.

Scientific vocabulary repurposed for emotional devastation. "The Screwfly Solution," "Love Is the Plan the Plan Is Death," "The Women Men Don't See." She writes SF that uses biology and anthropology the way Chiang uses philosophy and math. Dark humor that doesn't cancel the horror. The feminist SF axis coheres with Le Guin and Butler without duplicating either.

**Unique contribution:** Scientific register as emotional delivery mechanism. The laugh that is the insight.
**Corpus:** ~300K words. Her Smoke Rose Up Forever (collected stories), Warm Worlds and Otherwise, Star Songs of an Old Primate, two novels.
**Weight:** 0.7x

## Coherence Matrix

What all 7 share (the negative principles):
- Short-to-medium sentences (no Faulkner, no Proust)
- Trust the reader (no hand-holding, no over-explanation)
- Darkness acknowledged without wallowing or performing it
- Ideas embedded in story, not bolted on
- Active voice dominant, concrete over abstract
- Subtext over surface
- No filler, no atmosphere-for-atmosphere's-sake

**Predicted synthetic voice:** Precise, restrained, idea-dense speculative prose that trusts the reader, carries darkness without performing it, and occasionally hits with compressed humor or emotional devastation.

## Judge Alignment

| Author | Gwern | Roon | Wales | Wahls |
|--------|-------|------|-------|-------|
| Le Guin | Precision, anthropological depth | Rigor over rhetoric | Clean functional prose | Political rigor + emotional specificity |
| Chiang | 5-star, explicitly cited | Idea over style | His literal benchmark for good AI writing | Same premise-consequence territory |
| Wolfe | Maintains a dedicated archive | Formal ambition encoding real ideas | Structural rigor beneath surface | Literary SF ambition |
| Jackson | Density-to-weight ratio | Anti-atmospheric padding | Structural setup/payoff mastery | Controlled tonal shifts |
| Butler | Anthropological depth | Shape-rotator embodiment | Consequence-following | Speculative premise + real stakes |
| O'Connor | Intellectual density per word | Every word earns its place | Nothing wasted | Humor as compression |
| Tiptree | Scientific rigor in fiction | Technical + verbal unity | Mechanical follow-through | Dark humor + devastation |

## Judge Research Summary

**Gwern:** Values invisible prose carrying dense ideas. 5-stars Chiang and Ishiguro. Maintains archives on Wolfe and Borges. "Prose so smooth it becomes invisible." Would catch stock phrases, redundancy, and atmospheric padding instantly.

**Roon:** Hardest to pin. Skeptical of verbal intelligence as terminal value ("wordcel vs shape rotator"). Wrote a Miltonic epic with GPT, suggesting respect for formal tradition. Would respond to writing that *thinks*, not just writes. Anti-purple, anti-performative.

**Alexander Wales:** Wrote "How to Write Fiction like an LLM" identifying exact failure modes: stock phrases, redundancy, purple prose, no genuine alternatives considered. Values mechanical consequence-following, authenticity within the world, coherence over spectacle. The most technically specific critic on the panel.

**Jamie Wahls:** "Transhumanism, regret, people falling in love with spaceships... with jokes and cups of tea." Tonal mixture (funny AND devastating simultaneously). Premise followed to emotional consequences. Specificity of image. Clarion 2019, MIRI-adjacent, Chiang/Egan territory.

**Where all four converge:** Invisible prose > literary prose. Ideas as the aesthetic event. Mechanical follow-through of premises. No stock phrases, no three-synonym lists, no atmosphere without purpose.

## Estimated Corpus Totals

| Author | Est. words | Weight | Effective words |
|--------|-----------|--------|----------------|
| Le Guin | ~500K | 1.0x | ~500K |
| Wolfe | ~400K | 0.6x | ~240K |
| Butler | ~400K | 0.8x | ~320K |
| Tiptree | ~300K | 0.7x | ~210K |
| Jackson | ~200K | 0.7x | ~140K |
| Chiang | ~175K | 0.9x | ~158K |
| O'Connor | ~150K | 0.8x | ~120K |
| **Total** | **~2.125M** | | **~1.688M effective** |

Note: Weights are suggestions for inverse-frequency sampling. The pipeline's existing clustering + stratification should handle most of this automatically. Chiang and O'Connor specifically benefit from upweighting because their corpora are nearly 100% usable paragraphs (no filler chapters, no worldbuilding padding).

## Works to Prioritize per Author

Not exhaustive. These are the highest-signal works for the target voice:

- **Le Guin:** The Left Hand of Darkness, The Dispossessed, The Ones Who Walk Away from Omelas, The Word for World Is Forest, "The Author of the Acacia Seeds"
- **Chiang:** All of it. Every story. Both collections cover-to-cover.
- **Wolfe:** The Book of the New Sun (Shadow, Claw, Sword, Citadel), The Fifth Head of Cerberus
- **Jackson:** The Haunting of Hill House, We Have Always Lived in the Castle, The Lottery and Other Stories
- **Butler:** Kindred, Parable of the Sower, Dawn, Bloodchild and Other Stories
- **O'Connor:** A Good Man Is Hard to Find (collection), Everything That Rises Must Converge (collection)
- **Tiptree:** Her Smoke Rose Up Forever (collected best), "The Screwfly Solution," "Love Is the Plan the Plan Is Death," "The Women Men Don't See," "Houston, Houston, Do You Read?"
