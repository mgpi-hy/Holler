# HOOT architecture

HOOT is a manifest-linked DAG. Rust owns corpus records, generation, provider
lifecycle, evaluation, and runtime types. Python owns numerical analysis,
splitting, quality/review, and deterministic provider dataset assembly. The
`holler_ml.hoot` package executes commands but does not replace subsystem
contracts.

State lives beneath one configured run directory. Each subsystem publishes a
commit manifest last; the orchestrator adds a stage manifest that fingerprints
the command, relevant production code, semantic config, direct inputs, and
declared outputs.

## System diagram

```mermaid
flowchart TD
    Operator((Operator)) --> CLI[HOOT CLI]
    CLI --> Runner[Manifest runner]
    Runner --> Corpus[Corpus export]
    Corpus --> Split[(Frozen split)]
    Split --> Analysis[Analysis fit/assignment]
    Analysis --> Profiles[(Registers/pacing/beats)]
    Profiles --> Synth[Two-step synthesis]
    Synth --> Pairs[(Canonical mirror records)]
    Pairs --> Quality[Quality and review]
    Quality --> Dataset[(Provider datasets)]
    Dataset --> Together{{Together training}}
    Together --> Registry[(Adapter registry)]
    Registry --> Eval{{Held-out inference}}
    Eval --> Report[(Terminal report)]
    Report --> Bundle[Runtime exporter]
    Profiles --> Bundle
    Bundle --> Runtime[(Runtime bundle)]
```

## Correctness boundaries

1. Work/component splits precede every learned fit.
2. Human prose is the only supervised target.
3. Pair files are canonical; JSONL and progress are derived.
4. Paid actions require explicit config and command authorization.
5. Test bytes remain frozen across inference.
6. A bundle requires a terminal passed report and real runtime parsing.

## Data flow

See the operator [artifact map](../../hoot.md#artifact-map) and module pages for
the exact producer/consumer contracts.
