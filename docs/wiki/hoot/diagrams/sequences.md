# HOOT sequence diagrams

## Verified stage resume

```mermaid
sequenceDiagram
    participant Operator
    participant CLI as HOOT CLI
    participant Runner
    participant Manifest
    participant Tool as Stage tool
    Operator->>CLI: run --config hoot.toml
    CLI->>Runner: run(selection)
    Runner->>Manifest: verify config/code/input/output hashes
    alt reusable
        Manifest-->>Runner: exact match
        Runner-->>Operator: reuse
    else stale or absent
        Runner->>Tool: execute argv under run lock
        Tool-->>Runner: output artifacts
        Runner->>Manifest: hash outputs and publish complete
        Runner-->>Operator: executed and verified
    end
```

## Mirror generation and assembly

```mermaid
sequenceDiagram
    participant Corpus
    participant Synth
    participant PairStore
    participant Quality
    participant Compiler
    Corpus->>Synth: target + true neighbors + frozen split
    Synth->>Synth: extract content
    Synth->>Synth: render neutral drafter input
    Synth->>PairStore: atomic MirrorRecord
    PairStore-->>Quality: pristine set + generation manifest
    Quality->>PairStore: journaled quality/review state
    PairStore-->>Compiler: authorized accepted records
    Compiler->>Compiler: rights/split/dedupe/contamination checks
    Compiler-->>Compiler: deterministic per-register JSONL + sidecars
```

## Paid training through runtime export

```mermaid
sequenceDiagram
    participant Operator
    participant HOOT
    participant LoRA
    participant Together
    participant Eval
    participant Export
    Operator->>HOOT: train --submit
    HOOT->>LoRA: global manifest --submit --resume
    LoRA->>Together: upload train/validation, preprocess, submit
    Together-->>LoRA: job IDs/status
    LoRA-->>HOOT: crash-safe adapters.ron
    Operator->>LoRA: status/poll until completed
    HOOT->>Eval: mirrors --live
    Eval->>Together: bounded base/adapter paired inference
    Eval-->>HOOT: terminal passed report
    HOOT->>Export: export-runtime --output explicit path
    Export-->>Operator: verified runtime bundle
```
