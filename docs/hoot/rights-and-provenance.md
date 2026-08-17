# Rights and provenance policy

This policy begins at corpus export and dataset assembly. Review of acquisition
sources and the repository's acquisition scripts is explicitly deferred to a
dedicated review; nothing here endorses a source or converts a legal theory
into a license.

## Exported provenance

Each corpus row preserves corpus and paragraph IDs, author, work/work ID,
narrative index, true preceding/following IDs, text hash, source path/URL,
license label, rights basis, license URL, redistribution/commercial flags,
jurisdiction, and evidence reference.

The free-form `license` label does not determine rights. `rights.basis` is an
explicit enum: `public_domain`, `licensed`, `user_owned`,
`statutory_exception`, or `unknown`.

## Assembly policy

Provider assembly permits:

- `public_domain`;
- `licensed` or `user_owned` only when redistribution and commercial-use flags
  are explicitly true;
- `statutory_exception` only with an explicit operator opt-in and a nonempty
  evidence reference.

`unknown` fails closed. A rights basis is a recorded assertion, not independent
legal verification. Human-authored targets never leave canonical provenance:
provider JSONL omits metadata, while sidecars bind every row back to the source
paragraph, rights record, split, generation attempt, quality result, and review.

## Required operator record

Before training, complete the run data card with:

- corpus/source inventory and excluded sources;
- reviewer and date for rights assertions;
- jurisdiction and evidence for every statutory-exception row;
- redistribution/commercial-use decision;
- provider data-retention terms reviewed;
- deletion/withdrawal procedure for challenged works;
- hashes of the corpus, split, quality, and dataset manifests.

Do not edit protected acquisition paths as part of a downstream training fix.
Correct metadata through a versioned corpus/export workflow and start a new
content-addressed run.
