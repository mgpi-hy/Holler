# Third-party notices

## sentence-transformers/all-MiniLM-L6-v2

HOLLER's optional repository-local embedding snapshot is
`sentence-transformers/all-MiniLM-L6-v2`, pinned to upstream revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.

- Source: <https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2>
- Pinned tree: <https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41>
- Declared license: Apache License 2.0; see `LICENSES/Apache-2.0.txt`.
- Upstream model card: `models/embedding/all-MiniLM-L6-v2/README.upstream.md`.
- Local asset lock and byte hashes: `models/embedding/manifest.toml`.

The pinned upstream tree declares `apache-2.0` in its model-card metadata but
does not contain a license file. HOLLER therefore includes the canonical
Apache License 2.0 text and preserves the upstream model card. This notice
records provenance; it is not a legal approval to redistribute the weights.
The repository owner must review the upstream-license caveat before publishing
the Git LFS object.

The model card identifies `nreimers/MiniLM-L6-H384-uncased` as the base model.
That base model declares the MIT license. The canonical MIT text is included at
`LICENSES/MIT.txt`; the base-model repository does not provide a separate
license file in its current tree.

Only the minimal PyTorch SentenceTransformers snapshot is included. TensorFlow,
ONNX, OpenVINO, Rust, and duplicate PyTorch exports are intentionally excluded.
