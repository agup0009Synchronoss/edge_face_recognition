# CPU-only phased plan: RetinaFace → 112×112 aligned faces → EdgeFace-S → clustering → cluster visualization

Use this as the **desktop proof-of-capability plan**. No Android yet. No ML Kit yet. The goal is to prove whether your dataset can support useful identity grouping from normal smartphone photos.

RetinaFace is a good desktop front-end because the official InsightFace RetinaFace model outputs **face bounding boxes and five facial landmarks in a single forward pass**, exactly what we need for recognition alignment. EdgeFace is a reasonable recognizer candidate because the repo provides pretrained lightweight models including `edgeface_s_gamma_05`, `edgeface_xs_gamma_06`, and `edgeface_xxs`; its inference example aligns the face first, then applies tensor conversion and mean/std normalization before embedding extraction.

---

## Goal 1 — Build the dataset ingestion and audit layer

**Purpose:** Understand the messiness of the local smartphone dataset before pretending recognition works.

Inputs:

```text
local_dataset/
  image_001.jpg
  image_002.heic
  image_003.png
  ...
```

For every image, record:

```text
image_id
file_path
file_name
extension
width
height
EXIF_orientation
created_time_if_available
read_success
error_reason
```

Rules:

- Apply **EXIF orientation correction first**.
- Do not overwrite originals.
- Convert everything internally to RGB.
- Keep a manifest CSV from the beginning.
- Skip corrupted/unreadable files but log them.

Deliverables:

```text
outputs/00_manifest/image_manifest.csv
outputs/00_manifest/read_failures.csv
```

Pass condition:

```text
95%+ readable images, or at least all failures clearly logged.
```

Do not jump to embeddings until the image-loading layer is clean. Dataset ingestion bugs create fake CV failures.

---

## Goal 2 — Detect all faces using RetinaFace

**Purpose:** Find every face candidate and extract RetinaFace’s bounding box + 5 landmarks.

RetinaFace should output:

```text
bbox
confidence
left_eye
right_eye
nose
left_mouth
right_mouth
```

The official RetinaFace documentation says the R50 pretrained model can output both **face bounding boxes** and **five facial landmarks** in one forward pass.

For each detected face, save:

```text
face_id
image_id
bbox_x1
bbox_y1
bbox_x2
bbox_y2
det_score
landmark_left_eye_x/y
landmark_right_eye_x/y
landmark_nose_x/y
landmark_left_mouth_x/y
landmark_right_mouth_x/y
face_width
face_height
```

Quality gates:

| Gate | Suggested starting rule |
|---|---|
| Detector confidence | keep ≥ 0.80 initially |
| Minimum face size | keep face width/height ≥ 60 px for audit; stricter later |
| Bad landmarks | reject if any 5-point landmark missing |
| Face outside image | reject or clamp only if safe |
| Extreme tiny faces | keep in failure/audit, do not embed initially |

Deliverables:

```text
outputs/01_detection/detections.csv
outputs/01_detection/detection_failures.csv
outputs/01_detection/preview_boxes/
```

Pass condition:

```text
Detection preview looks visually sane across random samples.
```

Do not trust CSVs alone. Save visual overlays with boxes and landmarks.

---

## Goal 3 — Align faces to canonical 112×112 crops

**Purpose:** Convert every detected face into a recognition-ready aligned face crop.

This is not “rotate the image and crop.” The correct version is:

```text
5 RetinaFace landmarks
  ↓
similarity transform / affine warp
  ↓
canonical 112×112 aligned RGB face
```

EdgeFace’s repo inference flow explicitly calls alignment before preprocessing and embedding extraction. InsightFace also treats RetinaFace and face alignment as separate but connected pieces in its face-analysis stack, with RetinaFace/SCRFD under detection and alignment methods under face alignment.

Save each face as an individual file:

```text
outputs/02_aligned_faces/
  face_000001.jpg
  face_000002.jpg
  face_000003.jpg
```

For every aligned crop, log:

```text
face_id
image_id
aligned_path
alignment_success
alignment_error_reason
source_bbox
source_landmarks
aligned_width = 112
aligned_height = 112
```

Quality gates:

| Gate | Rule |
|---|---|
| Crop size | exactly 112×112 |
| Color | RGB |
| Landmark order | left eye, right eye, nose, left mouth, right mouth |
| Transform | similarity transform, not naive crop |
| Visual audit | save contact sheets |

Deliverables:

```text
outputs/02_aligned_faces/*.jpg
outputs/02_alignment/alignment_manifest.csv
outputs/02_alignment/alignment_failures.csv
outputs/02_alignment/alignment_contact_sheets/
```

Pass condition:

```text
Random aligned faces show centered, upright, consistently scaled faces.
```

If the aligned crops look inconsistent, everything after this is garbage.

---

## Goal 4 — Generate EdgeFace embeddings on CPU

**Purpose:** Batch all aligned 112×112 faces through EdgeFace-S first.

Use:

```text
Primary: edgeface_s_gamma_05
Secondary: edgeface_xs_gamma_06
Optional: edgeface_xxs
```

The EdgeFace repo lists `edgeface_s_gamma_05` as a pretrained model and shows preprocessing with `ToTensor()` followed by normalization using mean/std `[0.5, 0.5, 0.5]`. The repo’s table reports `edgeface_s_gamma_05` at **3.65M parameters / 306.12 MFLOPs**, `edgeface_xs_gamma_06` at **1.77M parameters / 154 MFLOPs**, and `edgeface_xxs` at **1.24M parameters / 94.72 MFLOPs**.

For desktop CPU proof:

```text
aligned 112×112 RGB face
  ↓
float32 tensor
  ↓
normalize to [-1, 1]
  ↓
EdgeFace-S
  ↓
512-d embedding
  ↓
L2 normalize
```

Save:

```text
face_id
embedding_path/index
model_name
model_version
runtime
embedding_dim
embedding_norm
inference_latency_ms
```

Deliverables:

```text
outputs/03_embeddings/edgeface_s_embeddings.npy
outputs/03_embeddings/edgeface_s_embedding_manifest.csv
outputs/03_embeddings/latency_report.csv
```

Pass condition:

```text
All valid aligned faces produce stable 512-d normalized embeddings.
```

Important: even if EdgeFace returns embeddings directly, still L2-normalize before cosine search. Do not assume the model output is already normalized.

---

## Goal 5 — Run basic similarity sanity checks

**Purpose:** Before clustering, prove the embedding space is not broken.

Create quick checks:

```text
same image duplicate test
near-duplicate image test
random different-person test
self nearest-neighbor test
```

Generate:

```text
cosine score distribution
top-1 nearest neighbor per face
top-5 nearest neighbors per face
```

Output:

```text
face_id
nearest_face_id
nearest_score
same_source_image_flag
same_folder_flag_if_available
top5_face_ids
top5_scores
```

Deliverables:

```text
outputs/04_similarity/topk_neighbors.csv
outputs/04_similarity/cosine_score_distribution.png
outputs/04_similarity/nearest_neighbor_contact_sheets/
```

Pass condition:

```text
Nearest-neighbor sheets visually show mostly same-person matches.
```

If nearest neighbors are random, clustering will only create polished nonsense.

---

## Goal 6 — Cluster identities using multiple methods

**Purpose:** Compare identity grouping behavior across clustering strategies.

Do not rely on only one clustering method. Your community detection function is a good start, but it is threshold-sensitive. Run several methods and compare.

### Method A — Threshold community detection

This is close to what you posted:

```text
cosine similarity graph
edge if cosine ≥ threshold
community if enough connected neighbors
```

Use thresholds like:

```text
0.35, 0.40, 0.45, 0.50, 0.55, 0.60
```

Exact thresholds must come from your dataset. Do not blindly copy online numbers.

Best for:

```text
high-confidence face grouping
```

Weakness:

```text
can fragment identities if lighting/age/angle varies
```

### Method B — Connected components over cosine graph

Simpler than community detection:

```text
nodes = faces
edges = cosine ≥ threshold
clusters = connected components
```

Best for:

```text
exploratory grouping and recall-heavy clustering
```

Weakness:

```text
one bad bridge can merge two people
```

### Method C — Agglomerative clustering

Use cosine distance:

```text
distance = 1 - cosine_similarity
```

Best for:

```text
interpretable hierarchical grouping
```

Weakness:

```text
threshold still matters; can be expensive for large N
```

### Method D — HDBSCAN / DBSCAN-style density clustering

Use embeddings or precomputed cosine distance.

Best for:

```text
finding dense person clusters while leaving noise unclustered
```

Weakness:

```text
parameter tuning can become messy
```

### Method E — Two-stage clustering

This is probably the most practical:

```text
Stage 1: strict threshold clusters
Stage 2: merge cluster centroids if centroid cosine is high
Stage 3: keep uncertain faces as singleton/noise
```

This is closer to how real gallery face grouping systems behave.

Deliverables:

```text
outputs/05_clustering/community_detection_clusters.csv
outputs/05_clustering/connected_components_clusters.csv
outputs/05_clustering/agglomerative_clusters.csv
outputs/05_clustering/hdbscan_clusters.csv
outputs/05_clustering/cluster_comparison_report.csv
```

Cluster row format:

```text
cluster_id
method
threshold_or_params
face_id
image_id
aligned_path
nearest_cluster_score
is_singleton
```

Pass condition:

```text
At least one method produces visually coherent clusters without excessive false merges.
```

False merge is worse than false split. Splitting one person into 3 clusters is tolerable in a POC. Merging two different people into one identity cluster is bad.

---

## Goal 7 — Visualize clusters in grouped format

**Purpose:** Make results reviewable by humans.

Generate HTML/contact-sheet visualizations.

For each cluster:

```text
Cluster ID
Method
Threshold
Cluster size
Representative face
Grid of aligned faces
Optional source image thumbnails
Nearest confusing clusters
```

Visual outputs:

```text
outputs/06_visualization/community_detection/index.html
outputs/06_visualization/connected_components/index.html
outputs/06_visualization/agglomerative/index.html
outputs/06_visualization/hdbscan/index.html
```

Each cluster card should show:

```text
cluster_id
cluster_size
average intra-cluster cosine
minimum intra-cluster cosine
top representative faces
all member faces
source image links
```

Also create failure visualizations:

```text
detection failures
alignment failures
low-quality faces
singleton faces
possible false merges
possible duplicate clusters
```

Deliverables:

```text
outputs/06_visualization/index.html
outputs/06_visualization/failure_gallery.html
outputs/06_visualization/singletons.html
outputs/06_visualization/possible_false_merges.html
outputs/06_visualization/possible_duplicate_clusters.html
```

Pass condition:

```text
A human can review cluster quality in 10–15 minutes without opening raw folders manually.
```

---

## Goal 8 — Quantify cluster quality without labels

**Purpose:** Since your dataset may not have ground-truth identities, use proxy metrics.

Report:

```text
number of input images
number of detected faces
number of aligned faces
number of embedded faces
number of clusters
number of singleton faces
cluster size distribution
mean intra-cluster cosine
min intra-cluster cosine
nearest inter-cluster cosine
possible duplicate cluster pairs
possible false-merge clusters
```

Useful warnings:

| Signal | Meaning |
|---|---|
| Very large cluster with low min similarity | likely false merge |
| Many singleton faces | threshold too strict or alignment quality poor |
| Duplicate-looking clusters | threshold too strict |
| High inter-cluster centroid similarity | possible split identity |
| Low intra-cluster similarity | bad cluster purity |

Deliverables:

```text
outputs/07_reports/summary_report.md
outputs/07_reports/cluster_metrics.csv
outputs/07_reports/method_comparison.csv
```

Pass condition:

```text
You can explain which clustering method is safest and why.
```

---

## Goal 9 — Stress-test thresholds

**Purpose:** Find the operating region.

Run every clustering method across threshold sweeps:

```text
0.30
0.35
0.40
0.45
0.50
0.55
0.60
0.65
```

For each threshold, report:

```text
number of clusters
number of singletons
largest cluster size
mean cluster size
possible false merge count
possible split identity count
```

Deliverables:

```text
outputs/08_threshold_sweep/threshold_sweep_report.csv
outputs/08_threshold_sweep/threshold_sweep_plots/
outputs/08_threshold_sweep/best_threshold_contact_sheets/
```

Recommended decision rule:

```text
Pick the strictest threshold that still gives useful recall.
```

For face identity grouping, over-merging is the killer failure. Start conservative.

---

## Goal 10 — Produce final POC decision report

**Purpose:** Decide whether this pipeline is good enough to port to Android.

Final report should answer:

```text
Can RetinaFace reliably detect faces in this dataset?
Can 5-point alignment produce clean 112×112 crops?
Does EdgeFace-S produce useful identity separation?
Which clustering method is safest?
What threshold range seems usable?
What are the main failure modes?
Is this worth porting to Android?
```

Final deliverables:

```text
outputs/final_report/
  executive_summary.md
  full_metrics.csv
  best_clusters.html
  failure_gallery.html
  recommended_android_port_plan.md
```

---

## Recommended milestone order

### Milestone 1 — Detection audit

```text
Input images → RetinaFace detections → visual overlays
```

Success:

```text
faces and landmarks look correct.
```

### Milestone 2 — Alignment audit

```text
RetinaFace landmarks → 112×112 aligned crops → contact sheets
```

Success:

```text
aligned crops are upright, centered, and consistent.
```

### Milestone 3 — Embedding audit

```text
112×112 crops → EdgeFace-S embeddings → nearest-neighbor sheets
```

Success:

```text
nearest neighbors mostly look like same identity.
```

### Milestone 4 — Clustering audit

```text
embeddings → multiple clustering methods → grouped cluster HTML
```

Success:

```text
clusters are visually coherent and false merges are rare.
```

### Milestone 5 — Threshold selection

```text
sweep thresholds → compare cluster purity/coverage → choose default
```

Success:

```text
you have a defensible threshold range, not a random magic number.
```

### Milestone 6 — Android readiness decision

```text
desktop pipeline contract → Android-compatible preprocessing spec
```

Success:

```text
same alignment, same 112×112 crop, same normalization, same embedding logic can be ported.
```

---

## Suggested final folder layout for outputs only

Let Codex decide repo structure, but force clean outputs:

```text
outputs/
  00_manifest/
  01_detection/
  02_alignment/
  02_aligned_faces/
  03_embeddings/
  04_similarity/
  05_clustering/
  06_visualization/
  07_reports/
  08_threshold_sweep/
  final_report/
```

---

## Necessary links

- RetinaFace official InsightFace repo section: https://github.com/deepinsight/insightface/blob/master/detection/retinaface/README.md
- InsightFace face analysis repo, including RetinaFace/SCRFD and alignment modules: https://github.com/deepinsight/insightface
- EdgeFace GitHub repo with pretrained models and inference flow: https://github.com/otroshi/edgeface
- EdgeFace paper/project page from Idiap: https://www.idiap.ch/paper/edgeface/
- EdgeFace-S-Gamma Hugging Face model card; note the model card lists **CC-BY-NC-SA-4.0**, so do not assume commercial usability from that artifact without legal review: https://huggingface.co/Idiap/EdgeFace-S-GAMMA

---

## Final recommendation

For the CPU POC, use:

```text
Detector: RetinaFace
Landmarks: RetinaFace 5-point landmarks
Alignment: 5-point similarity transform
Crop: 112×112 RGB
Recognizer: EdgeFace-S-Gamma first
Backup recognizer: EdgeFace-XS-Gamma
Embedding metric: L2-normalized cosine similarity
Primary clustering: strict community detection + connected components comparison
Secondary clustering: agglomerative / HDBSCAN
Output: HTML cluster gallery + threshold sweep report
```

The first real decision point is not the clustering method. It is whether the **aligned crops are good**. If alignment is bad, clustering discussions are a waste of time.
