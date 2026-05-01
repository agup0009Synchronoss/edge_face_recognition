# Generic Data Science Pipeline Instructions for GitHub Copilot / Codex

Use this as a reusable project instruction guide for data science, ML, computer vision, NLP, analytics, and evaluation pipelines.  
The goal is simple: build pipelines that are reproducible, inspectable, modular, and not over-engineered.

---

## 1. Core Development Principles

Always optimize for:

1. **Reproducibility**
2. **Readable code**
3. **Clear input/output contracts**
4. **Small modular components**
5. **Inspectable intermediate artifacts**
6. **Simple configuration**
7. **Failure logging**
8. **Easy reruns**
9. **Human-reviewable outputs**
10. **Minimal unnecessary abstraction**

Avoid building a “framework” unless the project clearly requires one. Most data science pipelines need clean scripts, reliable configs, good logging, and organized outputs — not a giant architecture.

---

## 2. Environment Setup Rules

Always create an isolated Python environment.

Preferred tool:

```bash
uv
```

Use `uv` for dependency management and installation unless the project explicitly requires another tool.

Recommended setup:

```bash
uv venv
source .venv/bin/activate   # macOS/Linux
# or
.venv\Scripts\activate     # Windows

uv pip install -r requirements.txt
```

If starting a new project, prefer:

```bash
uv init
uv add pandas numpy scikit-learn matplotlib tqdm pydantic python-dotenv
```

Only add heavy dependencies when needed.

Bad practice:

```text
Installing random packages globally.
Mixing conda, pip, poetry, uv, and system Python without reason.
Adding dependencies before proving they are needed.
```

Good practice:

```text
Use one environment.
Pin or lock dependencies for serious projects.
Document setup steps clearly.
```

---

## 3. Repository Structure

Use a simple structure unless the project grows.

Recommended default:

```text
project/
  README.md
  pyproject.toml
  requirements.txt
  .gitignore
  .env.example

  configs/
    default.yaml

  data/
    raw/
    interim/
    processed/
    external/

  outputs/
    runs/
    reports/
    figures/
    logs/

  notebooks/
    exploration/

  src/
    __init__.py
    config.py
    io.py
    preprocessing.py
    features.py
    modeling.py
    evaluation.py
    visualization.py
    utils.py

  scripts/
    run_pipeline.py
    run_evaluation.py
    generate_report.py

  tests/
    test_io.py
    test_preprocessing.py
```

Do not over-split files too early. If a file is under ~300–500 lines and still readable, it may not need to be split.

---

## 4. Data Handling Rules

Never modify raw data in place.

Use this flow:

```text
raw data
  → validation/audit
  → interim cleaned data
  → processed modeling/evaluation data
  → outputs/reports
```

Always create a manifest for input data when possible.

A data manifest should include:

```text
file_path
file_name
file_type
file_size
read_status
row_count / image_size / document_count if applicable
error_reason if failed
timestamp
```

For every pipeline, save:

```text
what was read
what failed
what was skipped
why it was skipped
what was produced
```

Silent failure is unacceptable.

---

## 5. Configuration Rules

Use configuration files for values that are likely to change.

Good config values:

```text
input paths
output paths
model names
thresholds
batch sizes
random seeds
train/test split parameters
evaluation settings
visualization limits
```

Avoid hardcoding paths inside core logic.

Bad:

```python
df = pd.read_csv("/Users/me/Desktop/final_final_data.csv")
```

Good:

```python
df = read_input(config.input_path)
```

Use a `configs/default.yaml` or simple `.env` file where appropriate.

Do not build complex config systems unless needed.

---

## 6. Pipeline Design

Every serious pipeline should have clear stages.

Example:

```text
1. ingest
2. validate
3. preprocess
4. feature extraction
5. model inference / training
6. postprocessing
7. evaluation
8. visualization
9. reporting
```

Each stage should:

```text
accept clear inputs
produce clear outputs
log what happened
save intermediate artifacts where useful
be rerunnable
```

For long-running pipelines, support resume behavior when practical.

---

## 7. Logging and Error Handling

Always use logging instead of random print statements for reusable scripts.

Use print only for small exploratory scripts or very simple CLI progress messages.

Every run should create:

```text
outputs/logs/run_<timestamp>.log
```

Log at minimum:

```text
pipeline start/end
config used
number of records/files processed
number of failures
major parameters
output location
runtime
```

For failures, log:

```text
item id
file path or record id
exception type
error message
stage where it failed
```

Do not crash the entire pipeline because one image, document, row, or file failed — unless that failure invalidates the whole run.

---

## 8. Output Management

Every pipeline run should write to a unique output directory.

Recommended:

```text
outputs/runs/2026-05-01_14-30-22/
  config_used.yaml
  logs/
  manifests/
  intermediate/
  final/
  reports/
  figures/
```

Do not dump everything into the project root.

Do not overwrite important outputs without confirmation or versioned run folders.

Always save a copy of the config used for the run.

---

## 9. Reproducibility Rules

Set random seeds when randomness is involved.

Track:

```text
code version if possible
config used
input dataset version/path
model version
dependency versions
random seed
runtime environment
```

For ML experiments, record:

```text
training parameters
model parameters
metrics
evaluation dataset
thresholds
artifact paths
```

If results cannot be reproduced, they are weak results.

---

## 10. Notebook Rules

Use notebooks for exploration, not production pipelines.

Good notebook usage:

```text
EDA
quick visualization
hypothesis testing
debugging examples
metric exploration
```

Bad notebook usage:

```text
production pipeline hidden across 40 cells
manual state-dependent execution
hardcoded paths everywhere
no saved outputs
```

Once logic stabilizes, move it into `src/` or `scripts/`.

Notebook should call reusable functions, not become the source of truth.

---

## 11. Code Style

Write boring, readable Python.

Prefer:

```text
small functions
clear names
type hints for public functions
docstrings for non-obvious logic
simple data classes or pydantic models where helpful
explicit inputs and outputs
```

Avoid:

```text
giant functions
clever one-liners
unnecessary inheritance
magic global variables
hidden state
overly abstract base classes
premature plugin systems
```

A good function usually does one thing.

---

## 12. Data Validation

Validate early.

For tabular data, check:

```text
required columns
data types
null rates
duplicate keys
range constraints
row counts
unexpected categories
date parsing
```

For image/video/audio data, check:

```text
file readability
dimensions
color channels
corruption
duration
format
orientation metadata
```

For text/NLP data, check:

```text
empty strings
encoding issues
language assumptions
length distribution
duplicate documents
malformed JSON/HTML
```

Never assume the input is clean.

---

## 13. Model Inference Guidelines

For inference pipelines, always define:

```text
input format
preprocessing steps
model input shape
model dtype
normalization
batching behavior
output format
postprocessing
thresholds
failure behavior
```

Save inference outputs with stable IDs.

Example output table:

```text
item_id
input_path
model_name
model_version
prediction
score
threshold
status
error_reason
latency_ms
```

Batch inference should support:

```text
batch size control
progress bar
partial failure handling
resume if practical
```

---

## 14. Evaluation Guidelines

Do not report only one metric.

For classification:

```text
accuracy
precision
recall
F1
confusion matrix
per-class metrics
threshold sweep if scores exist
```

For retrieval/search/clustering:

```text
top-k examples
nearest-neighbor audits
intra-cluster similarity
inter-cluster similarity
cluster size distribution
failure gallery
manual review samples
```

For regression:

```text
MAE
RMSE
R²
residual plots
error by segment
```

For ranking:

```text
precision@k
recall@k
MRR
NDCG
qualitative examples
```

Always include qualitative inspection when possible. Metrics alone can lie.

---

## 15. Visualization and Human Audit

Every data science pipeline should produce human-reviewable outputs.

Examples:

```text
HTML reports
CSV summaries
plots
contact sheets
sample predictions
failure galleries
confusion examples
top-k examples
before/after comparisons
```

Visual review catches bugs that metrics miss.

For computer vision especially, always save:

```text
input preview
detected boxes/masks/landmarks if applicable
processed crops
failure examples
random success examples
edge cases
```

---

## 16. Threshold Selection

Never hardcode a threshold because it “looked good once.”

Use threshold sweeps.

For each threshold, report:

```text
coverage
precision/recall tradeoff if labels exist
number of accepted/rejected items
failure patterns
qualitative examples
```

Save the threshold decision in the final report.

If no labels exist, use proxy metrics and human review.

---

## 17. Performance and Scaling

Start simple, then optimize.

First prove correctness on:

```text
10 samples
100 samples
1,000 samples
full dataset
```

Measure:

```text
runtime per stage
memory usage if relevant
throughput
failure rate
output size
```

Do not optimize before correctness is proven.

Add multiprocessing, GPU, vector databases, distributed processing, or caching only when the bottleneck is real.

---

## 18. Testing Guidelines

At minimum, test:

```text
config loading
file reading
preprocessing functions
shape transformations
data validation
metric calculations
edge cases
```

For ML/data pipelines, tests should focus on contracts:

```text
input shape
output shape
required columns
expected file creation
stable IDs
normalization ranges
non-null outputs
```

Do not aim for fake 100% coverage. Aim for catching the mistakes that would silently corrupt results.

---

## 19. Git and Version Control

Use Git from the start.

Commit:

```text
source code
configs
small sample files if allowed
documentation
tests
```

Do not commit:

```text
large datasets
model weights unless intentionally versioned
secrets
.env files
huge outputs
cache folders
temporary notebooks
```

Use `.gitignore` properly.

Recommended `.gitignore` entries:

```text
.venv/
__pycache__/
.ipynb_checkpoints/
.env
data/raw/
data/interim/
data/processed/
outputs/
*.log
*.npy
*.pkl
*.pt
*.onnx
```

Adjust based on project needs.

---

## 20. Documentation Rules

Every project should have a README with:

```text
project goal
setup instructions
how to run
expected inputs
expected outputs
pipeline stages
main configs
known limitations
next steps
```

Every serious run should produce a final report with:

```text
what was done
data used
methods used
metrics
visual examples
failure modes
recommendation
```

Do not leave future-you guessing.

---

## 21. Secrets and Credentials

Never hardcode secrets.

Use:

```text
.env
environment variables
secret managers if needed
```

Provide:

```text
.env.example
```

Example:

```text
API_KEY=your_key_here
DATA_ROOT=/path/to/data
```

Do not commit actual credentials.

---

## 22. Dependency Discipline

Before adding a dependency, ask:

```text
Is this necessary?
Is it maintained?
Is the license acceptable?
Is it lightweight enough?
Can standard library or existing dependency do this?
```

Avoid adding big frameworks for small tasks.

For serious/commercial work, check licenses for:

```text
models
datasets
code repos
pretrained weights
evaluation data
```

Code license and model-weight license can differ.

---

## 23. Practical Defaults

Unless project-specific needs override this, use:

```text
Python: 3.10 or 3.11
Environment: uv
DataFrames: pandas
Numerics: numpy
ML baseline: scikit-learn
Plots: matplotlib
Progress: tqdm
Config: YAML or TOML
Validation: pydantic or simple explicit checks
Logging: Python logging
Reports: Markdown + CSV + optional HTML
```

Keep defaults boring. Boring is maintainable.

---

## 24. What Copilot / Codex Should Do

When generating code, always:

```text
ask for or infer clear inputs and outputs
create modular functions
avoid hardcoded local paths
write readable code
include basic logging
include basic validation
save outputs to organized folders
make scripts runnable from CLI
avoid unnecessary abstraction
include minimal tests where useful
document assumptions
```

When modifying code:

```text
preserve existing behavior unless asked
avoid rewriting the whole project unnecessarily
make small targeted changes
explain important changes briefly
update docs/configs if behavior changes
```

When uncertain:

```text
choose the simplest robust implementation
leave clear TODOs only where genuinely needed
do not invent fake data unless explicitly asked
do not silently ignore errors
```

---

## 25. Common Anti-Patterns to Avoid

Avoid these:

```text
one giant notebook as the entire project
hardcoded absolute paths
no environment file
no README
no logging
no failure CSV
no saved config
random thresholds
metrics without examples
examples without metrics
manual file moving
overwriting outputs
global variables everywhere
premature object-oriented architecture
adding LangChain/vector DB/GPU/distributed stack before needed
```

Most bad data science projects fail from sloppiness, not lack of fancy tools.

---

## 26. Minimum Definition of Done

A pipeline is not “done” until it has:

```text
[ ] reproducible environment
[ ] clear README
[ ] configurable input/output paths
[ ] raw data preserved
[ ] manifest of processed inputs
[ ] logged failures
[ ] saved intermediate outputs where useful
[ ] final outputs in organized folder
[ ] metrics/report
[ ] visual/manual audit samples
[ ] known limitations documented
[ ] rerun instructions
```

If these are missing, the pipeline is still a prototype, not a reliable asset.

---

## 27. Preferred Tone for Generated Work

Be direct and practical.

Do not over-explain obvious code.

Do not over-engineer.

Prefer working, inspectable, boring code over clever abstractions.

When making tradeoffs, state them clearly.

When something is risky, mark it clearly.

When assumptions are made, document them.
