# Corpus Acquisition List

Priority-ordered per author. Stars (*) mark highest-signal works for training. Total target: ~2M raw words, ~1.7M effective after weighting.

## 1. Ursula K. Le Guin (~500K words target)

| Work | Type | Est. Words | Notes |
|------|------|-----------|-------|
| * The Left Hand of Darkness | Novel | ~90K | Anchor text. Anthropological SF at its best. |
| * The Dispossessed | Novel | ~100K | Political SF, dual structure, peak Le Guin. |
| * The Ones Who Walk Away from Omelas | Story | ~3K | Every paragraph is training-grade. |
| * The Word for World Is Forest | Novella | ~30K | Tight, angry, focused. |
| A Wizard of Earthsea | Novel | ~56K | Simple prose, mythic register. Good range. |
| The Tombs of Atuan | Novel | ~50K | Claustrophobic, interior. Different register from LHoD. |
| The Lathe of Heaven | Novel | ~55K | Tight SF novel. Clean. |
| * "The Author of the Acacia Seeds" | Story | ~3K | Compressed, playful, strange. |
| "The Ones Who Stay and Fight" | Story | ~4K | Late Le Guin, sharper. |
| The Birthday of the World (collection) | Stories | ~80K | Wide range of registers. |

## 2. Ted Chiang (~175K words, take everything)

| Work | Type | Est. Words | Notes |
|------|------|-----------|-------|
| * Stories of Your Life and Others | Collection | ~83K | All 8 stories. |
| * Exhalation: Stories | Collection | ~92K | All 9 stories. Includes Lifecycle (~30K) and Anxiety (~20K). |

That's the complete published fiction. Use all of it.

## 3. Gene Wolfe (~300K words target, curate carefully)

| Work | Type | Est. Words | Notes |
|------|------|-----------|-------|
| * The Shadow of the Torturer | Novel | ~90K | BotNS vol 1. The prose model to learn. |
| * The Claw of the Conciliator | Novel | ~95K | BotNS vol 2. |
| * The Sword of the Lictor | Novel | ~85K | BotNS vol 3. Tightest of the four. |
| * The Citadel of the Autarch | Novel | ~80K | BotNS vol 4. |
| * The Fifth Head of Cerberus | Novel/3 novellas | ~65K | Peak Wolfe density. Three nested narratives. |
| The Island of Doctor Death and Other Stories | Collection | ~70K | Best short Wolfe. |

Skip: Long Sun, Short Sun (more diffuse prose), Latro novels (historical, different register), Peace (too subtle for statistical extraction).

## 4. Shirley Jackson (~200K words target)

| Work | Type | Est. Words | Notes |
|------|------|-----------|-------|
| * The Haunting of Hill House | Novel | ~70K | Perfect tension architecture. |
| * We Have Always Lived in the Castle | Novel | ~50K | First-person unreliable. Every sentence placed. |
| * The Lottery and Other Stories | Collection | ~60K | Includes "The Lottery," "Charles," "The Daemon Lover." |
| The Sundial | Novel | ~65K | Underrated. Apocalyptic comedy. Grotesque humor. |
| "The Summer People" | Story | ~5K | Domestic dread, peak form. |

Skip: Life Among the Savages, Raising Demons (memoir/humor, wrong register), The Road Through the Wall (early, less distinctive).

## 5. Octavia Butler (~350K words target)

| Work | Type | Est. Words | Notes |
|------|------|-----------|-------|
| * Kindred | Novel | ~70K | Embodied time travel. Raw, physical, declarative. |
| * Parable of the Sower | Novel | ~85K | Diary format, survival prose. |
| * Parable of the Talents | Novel | ~95K | Harder, angrier. Different register from Sower. |
| * Dawn (Xenogenesis 1) | Novel | ~70K | Alien embodiment. Butler at her most speculative. |
| Adulthood Rites (Xenogenesis 2) | Novel | ~75K | Shifts perspective, different voice. |
| * Bloodchild and Other Stories | Collection | ~30K | Title story is a masterclass. Includes essays (skip those). |
| "Speech Sounds" | Story | ~5K | Compression, violence, restraint. |

Skip: Patternmaster series (early, less distinctive), Fledgling (vampire novel, different project), Imago (completionist only).

## 6. Flannery O'Connor (~150K words, take everything fiction)

| Work | Type | Est. Words | Notes |
|------|------|-----------|-------|
| * A Good Man Is Hard to Find and Other Stories | Collection | ~55K | All 10 stories. 100% usable. |
| * Everything That Rises Must Converge | Collection | ~55K | All 9 stories. Posthumous, equally sharp. |
| * Wise Blood | Novel | ~60K | Grotesque compression in novel form. |
| The Violent Bear It Away | Novel | ~55K | Heavier, more prophetic. |

Skip: Mystery and Manners (essays, nonfiction), The Habit of Being (letters), prayer journals.

Note: Both story collections are pure signal. No filler stories, no weak entries. Weight these heavily.

## 7. James Tiptree Jr. (~250K words target)

| Work | Type | Est. Words | Notes |
|------|------|-----------|-------|
| * Her Smoke Rose Up Forever | Collection | ~120K | The definitive Tiptree. 18 best stories. Start here. |
| * "The Screwfly Solution" (as Raccoona Sheldon) | Story | ~8K | Biology as horror. Perfect compression. |
| * "Love Is the Plan the Plan Is Death" | Story | ~6K | Alien POV, rhythmic, devastating. |
| * "The Women Men Don't See" | Story | ~10K | In HSRUF but flag it for quality. |
| * "Houston, Houston, Do You Read?" | Novella | ~20K | Feminist SF at its sharpest. |
| Warm Worlds and Otherwise | Collection | ~80K | Early Tiptree, some overlap with HSRUF. |
| * "The Girl Who Was Plugged In" | Novella | ~15K | Cyberpunk before cyberpunk. Voice-heavy. |
| Star Songs of an Old Primate | Collection | ~70K | Later work, wider range. |

Skip: Brightness Falls from the Air (novel, diffuse), Up the Walls of the World (novel, less distinctive than stories). Tiptree's strength is short form.

## Acquisition Priority Order

If sourcing is a bottleneck, get these first (highest signal-to-effort):

1. **Chiang** - both collections (smallest, 100% usable, all judges converge)
2. **O'Connor** - both story collections + Wise Blood (small, dense, no filler)
3. **Tiptree** - Her Smoke Rose Up Forever (one book covers the best material)
4. **Jackson** - Hill House + Castle + Lottery collection (three books, core voice)
5. **Le Guin** - Left Hand + Dispossessed + Word for World Is Forest (anchors)
6. **Butler** - Kindred + Parable of the Sower + Dawn (three distinct registers)
7. **Wolfe** - Book of the New Sun tetralogy + Fifth Head (large but worth it)

## Format Notes

Pipeline accepts plain .txt (UTF-8). Gutenberg format auto-detected and stripped. Double-newline paragraph boundaries. The chunker handles dialogue grouping and splits long paragraphs at sentence boundaries (configurable --max-words, --min-words).
