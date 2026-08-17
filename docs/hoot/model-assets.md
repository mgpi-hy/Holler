# Local embedding model asset

HOOT pins `sentence-transformers/all-MiniLM-L6-v2` at revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.

- Output dimension: 384
- Maximum sequence length: 256 word pieces; longer inputs are truncated
- Weight file: `model.safetensors`, 90,868,376 bytes
- Weight SHA-256: `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`
- Normalization: disabled for the embedding pipeline; quality scoring requests
  normalized vectors explicitly

The exact allowlisted snapshot lives under
`models/embedding/all-MiniLM-L6-v2/`. Only `model.safetensors` uses Git LFS.
`models/embedding/manifest.toml` locks every filename, size, and SHA-256.

## Verify and recover

```bash
git lfs pull --include='models/embedding/all-MiniLM-L6-v2/model.safetensors'
python -m holler_ml.embedding.model_store verify
python -m holler_ml.embedding.model_store resolve
```

Normal resolution is offline-only and never falls back to a mutable Hub
branch. If a verified snapshot is absent, recovery is an explicit network
operation:

```bash
python -m holler_ml.embedding.model_store fetch --allow-download
```

Fetch uses the locked revision, an allowlist, a temporary directory, byte
verification, and atomic installation. `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1` are suitable for production/offline tests.

## Distribution and license note

The upstream model-card metadata declares Apache-2.0, while the pinned model
tree does not contain a license file. This repository preserves the upstream
card, includes the canonical Apache-2.0 text, attributes the MIT-licensed base
model, and records the caveat in `THIRD_PARTY_NOTICES.md`. That record is not a
legal approval. The owner must review redistribution rights and Git LFS quota
before publishing or mirroring the weight object.
