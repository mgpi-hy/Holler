# Core type diagram

```mermaid
classDiagram
    class HootConfig {
        +stages
        +workspace
        +external
        +load(path)
    }
    class HootRunner {
        +plan()
        +run()
        +status()
        +verify()
    }
    class StageRecord {
        +status
        +config_sha256
        +code_sha256
        +inputs
        +outputs
    }
    class MirrorRecord {
        +pair_id
        +source
        +register
        +split
        +input_text
        +target_text
        +quality
        +reviews
    }
    class DatasetManifest {
        +registers
        +files
        +counts
    }
    class AdapterRegistry {
        +adapters
        +find_submission()
        +update_from_job()
    }
    class MirrorValidationReport {
        +status
        +terminal
        +frozen_test_artifacts
        +registers
    }
    class RuntimeBundleManifest {
        +inputs
        +outputs
        +runtime_defaults
    }

    HootConfig --> HootRunner
    HootRunner --> StageRecord
    MirrorRecord --> DatasetManifest : compiled into
    DatasetManifest --> AdapterRegistry : binds training
    AdapterRegistry --> MirrorValidationReport : evaluated by
    MirrorValidationReport --> RuntimeBundleManifest : authorizes
```

Rust and Python use independent strict readers at language boundaries. Shared
fixtures, byte hashes, and real runtime deserialization are the cross-language
oracles.
