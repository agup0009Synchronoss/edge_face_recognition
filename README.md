# edge_face_recognition

CPU-only desktop proof-of-capability for face grouping from local smartphone photos using RetinaFace detection + EdgeFace embeddings + clustering.

Pipeline:

```text
images → manifest → detection (RetinaFace + 5 landmarks)
       → 112×112 aligned RGB crops → EdgeFace embeddings
       → cosine similarity → clustering → visual review + reports
```

See [.github/copilot-instructions.md](.github/copilot-instructions.md) for full project rules and contracts.
See [cpu_only_face_clustering_poc_plan.md](cpu_only_face_clustering_poc_plan.md) for the staged plan.

## Setup

```powershell
uv venv
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

## Status

Repo initialized — pipeline implementation pending.
