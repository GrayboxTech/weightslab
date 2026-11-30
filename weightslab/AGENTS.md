# WeightsLab — agent context for users & debugging

Portable context for AI coding agents (and their humans) to **install, run,
integrate, and debug WeightsLab / Weights Studio** without reverse-engineering
the system first. Covers two repos: **weightslab** (Python backend — training
instrumentation, data ledger, gRPC service, shared proto) and **weights_studio**
(browser frontend that inspects/edits a *running* experiment).

> File/line refs drift — verify against current source. Env var names/defaults
> are stable; authoritative reference is `weightslab/docs/configuration.rst`.

---

## 0. Loading this guide into Claude Code

- **Repo checkout:** committed as `AGENTS.md`; a gitignored `CLAUDE.md` copy at
  the root gets auto-loaded every session. Nothing to do.
- **`pip install weightslab` only** (no checkout): absolute paths are fragile
  across venvs/OS. Use a skill that locates the installed copy at runtime —
  `~/.claude/skills/weightslab/SKILL.md`:

  ```yaml
  ---
  name: weightslab
  description: Load the WeightsLab debugging & integration guide for weightslab/weights_studio problems (connection, TLS, env vars, training hangs, rendering, wl.* integration).
  ---
  !`python -c "import weightslab, os; print(open(os.path.join(os.path.dirname(weightslab.__file__), 'AGENTS.md')).read())"`

  Use the guide above to diagnose or implement the user's request.
  ```

  Requires the guide shipped as package data (`weightslab/weightslab/AGENTS.md` — see §7).
- **Quick-and-dirty:** copy this file to `~/.claude/WEIGHTSLAB.md`, `@`-import it
  from `~/.claude/CLAUDE.md`.

---

## 1. What it is, how the pieces connect

A user wraps their PyTorch training script with WeightsLab so a running
experiment becomes inspectable/editable; Weights Studio is the UI.

```
Browser  →  Weights Studio :8080 (grpc-web → grpc proxy)  →  Python gRPC servicer  →  training loop
```

- Weights Studio server: pure-Python HTTP server, serves the bundled SPA and
  translates grpc-web↔gRPC. No Docker, no Envoy. `wl.serve()` runs it in a
  background thread of the training process (up with the backend, opens the
  browser, gone at exit); `weightslab start` runs it as its own process (UI that
  outlives runs, chosen experiment dir, remote/tunnel). `wl.serve()` skips its
  own when a `weightslab start` already serves its gRPC port, in Colab, with
  `serving_ui=False` or `WEIGHTSLAB_SERVE_UI=0`. Neither running ⇒ no UI to load.
- gRPC servicer and training loop share **one process, different threads**,
  coordinated by locks in `weightslab/weightslab/components/global_monitoring.py`.
- Proto is the single source of truth: `weightslab/weightslab/proto/experiment_service.proto`.

---

## 2. Install & run

```bash
pip install weightslab
# or with uv: uv add weightslab | uv pip install weightslab --torch-backend=auto
# CLI only:   uvx --torch-backend=auto weightslab start | uv tool install weightslab
```

With uv, choose the PyTorch build with `--torch-backend` (`auto`, `cpu`,
`cu126`, ...), never with `--extra-index-url`: uv takes each package from the
first index that has it, and the PyTorch index holds an old `torchmetrics`
(resolution fails with "only torchmetrics==1.0.3 is available"). Full recipe,
including a uv project that pins torch to a CUDA index: `docs/quickstart.rst`.

```python
import weightslab as wl
# wrap objects so the studio can see/edit them (§3), then:
wl.serve(serving_grpc=True, serving_cli=True)
# ... training loop ...
wl.keep_serving()   # keep process alive for the UI
```

Running the script opens Weights Studio: `wl.serve()` serves it at
http://localhost:8080 by default (busy port ⇒ a free one; URL printed). No second
terminal needed. Optional, for a UI that outlives the run (`wl.serve()` then uses it):

```bash
weightslab start   # http://localhost:8080 by default
```

For a new script, pick the closest match in
`weightslab/weightslab/examples/{PyTorch,Lightning,Ultralytics,Usecases}/<usecase>/main.py`
via the decision table in §3.9, then copy its `wl.*` calls — §3 documents that
whole API surface (reactive signals, group signals, the Ultralytics mixin,
etc. aren't in the `.rst` docs; the examples are the primary source).

TLS/UI deploy details: `weightslab/docs/weights_studio.rst`. TLS turns on once
certs exist: `weightslab se` once, then `weightslab start` and the backend use
them automatically (`--no-certs` forces HTTP); `wl.serve()`'s own UI follows the
backend's TLS. Windows: `se` uses the
PowerShell script + Windows `openssl`; `--force-ubuntu` uses WSL bash instead.

---

## 3. The integration API (`import weightslab as wl`)

How to wire a new training script correctly with no docs access — every verb
and kwarg here is real, taken from a shipping example under
`weightslab/weightslab/examples/` and checked against `weightslab/src.py`.

### 3.1 Lifecycle

```python
import weightslab as wl

wl.watch_or_edit(..., flag=...)                            # register objects (§3.2)
wl.serve(serving_grpc=True, serving_cli=True)    # background threads, same process
wl.start_training(timeout=3)                     # let UI/CLI attach before stepping
# ... training loop, guarded (§3.5) ...
wl.keep_serving()                                # block so the process/UI survives
```

- Register every object with `watch_or_edit` **before** `wl.serve`, using the parameter flag to define which object category it is.
- `timeout=0` skips the pre-start wait entirely.
- Skip `keep_serving()` for a script that should exit after writing a report
  (`Usecases/*signals*` examples); include it otherwise.
- Tabular examples (`wl-fraud-detection`, `wl-ads-recommendation`) pass only
  `serving_grpc=` to `serve` — no `serving_cli`.

### 3.2 `wl.watch_or_edit(obj, flag=..., **kwargs)`

Registers/wraps `obj` in the global ledger (`backend/ledgers.py`,
`GLOBAL_LEDGER`) and returns a live proxy. `flag` matches by substring
(case-insensitive).

| flag | wraps | key kwargs |
|---|---|---|
| `"hyperparameters"` | plain `dict` | `defaults=parameters`, `poll_interval=1.0`, optional `name=` |
| `"model"` | `nn.Module` | `device=`; `compute_dependencies=False` (skip arch-op dependency graph when not editing architecture); `forced_model_wrapping=True` (Ultralytics only — load current object, not a checkpoint) |
| `"optimizer"` | `torch.optim.Optimizer` | none typically; build from the **watched** model's `.parameters()` |
| `"data"` | `Dataset` → tracked `DataLoader` | `loader_name=`, `batch_size=`, `shuffle=`, `is_training=`, `compute_hash=False`, `collate_fn=`, `preload_labels=`, `preload_metadata=` (both `True` for tabular — §3.4), `enable_h5_persistence=`, `num_workers=`; point-cloud/array data adds `array_autoload_arrays=`, `array_return_proxies=`, `array_use_cache=` |
| `"loss"` | `reduction="none"` criterion | `signal_name=`/`name=` (aliases), `log=True`, `per_sample=True` (one value/sample), `per_instance=True` (one value per `(sample_id, annotation_id)` — multi-box/mask samples); called as `criterion(preds_raw, targets, batch_ids=ids, preds=preds)` |
| `"metric"` | anything with `.compute()`/`.forward()` | same as `"loss"` |

Registering `flag="loss"` auto-enrolls the signal for the background
loss-shape classifier (§3.6) unless overridden via `@wl.signal_classifier`.

Objects need a `__name__` — set `obj.__name__ = "..."` manually if missing
(plain callables/custom loss modules).

Hyperparameter proxy supports both `hp.get("lr")` and `hp["lr"]`, and stays
live (reflects later edits/re-registration).

**Configuration discipline (REQUIRED).** Before writing any other code,
collect every tunable value for the script — `batch_size`, `learning_rate`,
`num_workers`, step budget, dataset paths, model dims, anything a user might
reasonably want to change — into ONE plain dict (e.g. `CONFIG = {...}`, or a
`parameters` dict loaded from YAML with `.setdefault(...)` calls, as in
`PyTorch/wl-fraud-detection/main.py`). Wrap that dict **first**, via
`hp = wl.watch_or_edit(CONFIG, flag="hyperparameters", defaults=CONFIG)`,
**before** constructing the model, optimizer, or data loaders. Every
downstream construction must then read its value from `hp`
(`hp["batch_size"]`/`hp.get("batch_size", ...)`) — never as a hardcoded
literal passed directly into a constructor, and never from a second, un-wrapped
copy of the same value. A value that isn't sourced from the wrapped dict is
invisible to the UI/agent's hyperparameter tuning (`set_hyperparam`, the HP
panel) — it *looks* configurable but silently can't be changed, because
nothing is reading back from the live proxy. Concretely: `DataLoader(...,
batch_size=4)` with a literal `4` is wrong even if `CONFIG["batch_size"]`
exists elsewhere in the file; it must be `DataLoader(..., batch_size=hp["batch_size"])`.

**The dict must follow the WeightsLab config shape, not an invented one.**
`set_hyperparam`/`show_config` resolve a handful of semantic names to fixed
dotted paths (`_HP_ALIASES` in `trainer/services/data_service.py`) and try
those paths **in order, using the first one that already exists** — they
never invent a new key. A same-meaning value under a different name (e.g.
`"epochs"` instead of `training_steps_to_do`, `"eval_every_epochs"` instead of
`eval_full_to_train_steps_ratio`) silently falls outside that resolution and
can't be tuned from the UI/agent at all, even though the dict has *a* key for
it. Every generated or rewritten config — regardless of usecase — must use
these exact top-level names and nesting, matching every shipped example
(`PyTorch/wl-classification`, `PyTorch/wl-fraud-detection`, …):

```python
CONFIG = {
    "experiment_name": "...",
    "device": "auto",                          # resolved to cuda/cpu AFTER wrapping, never baked in as a literal
    "root_log_dir": None,                       # or an explicit path; None -> a tempdir is created and logged
    "training_steps_to_do": 1_000_000,          # WL counts training STEPS (model.get_age()), never "epochs"/an epoch loop
    "eval_full_to_train_steps_ratio": 100,      # -> agent's "eval ratio" tuning; NOT "eval_every_epochs"/"eval_every_n"
    "experiment_dump_to_train_steps_ratio": 100,# -> agent's "dump ratio" tuning; NOT "dump_every_epochs"/"checkpoint_every"
    # Optional: keep only the k best of those dumps on one logged signal (docs/checkpointing.rst):
    # "checkpoint_manager": {"keep_best": {"signal": "val-acc", "k": 5, "mode": "max"}},
    "optimizer": {"lr": 1e-3},                  # nested under "optimizer" -> agent's "learning rate" tuning
    "data": {
        "train_loader": {"batch_size": 64},     # nested under "data.<loader_name>" -> agent's "batch size" tuning
        "test_loader": {"batch_size": 256},
    },
}
```

Anything with no semantic alias (`num_workers`, `grpc_port`, `start_timeout`,
model width/depth, dataset paths, …) still belongs as a key in this same
dict — never a bare literal in code — just without a required name; pick a
short, descriptive one and stay consistent within the file.

### 3.3 Per-sample / per-instance / grouped logging

Watched loss/metric objects call `save_signals` internally on every
forward/compute — call these yourself only for derived values or anything not
from a watched object:

- `wl.save_signals(batch_ids=ids, signals={...}, preds_raw=, targets=, preds=, log=True)` —
  one value per sample id. `log=False` → stored as metadata, not a plotted signal.
- `wl.save_instance_signals(...)` — internal use by `per_instance=True`; rarely called directly.
- `wl.save_group_signals(signals={...}, group_ids=[...], origin="train_loader")` —
  one row per group, for pairwise values (e.g. contrastive loss) that can't map
  to a single sample. Needs a dataset that emits a `group_id` in its metadata
  (`PyTorch/wl-image-generation`).
- `wl.trajectory_stats(values)` / `wl.classify_loss_shape(values)` — building
  blocks behind the loss-shape tag (§3.6); call directly only for a custom classifier.

### 3.4 `task_type`

Set `self.task_type = "..."` on **both** model and dataset before
`watch_or_edit`. Confirmed values:

| `task_type` | renders | set in |
|---|---|---|
| *(unset)* | classification (default) — also clustering, tabular, signal-tagging use cases | most examples |
| `"detection"` | 2D bounding boxes | `PyTorch/wl-detection/utils/{model,data}.py` |
| `"segmentation"` | instance/semantic masks | `PyTorch/wl-segmentation/utils/{model,data}.py` |
| `"detection_pointcloud"` | LiDAR point clouds, 2D or 3D (box column count disambiguates) | `Usecases/wl-{2d,3d}-lidar-detection/utils/{model,data}.py` |

No `task_type="tabular"` exists — tabular rendering comes from the dataset
exposing feature values as sample **metadata** (`preload_labels=True,
preload_metadata=True`); mirror `PyTorch/wl-fraud-detection`, not the image
classification example.

A dataset can implement `render_thumbnail_2d(...)` / `project_boxes_2d(...)`
for custom thumbnails — picked up automatically, no registration
(`Usecases/wl-3d-lidar-detection`, `CustomLidarDataset`).

### 3.5 Guard contexts (required)

```python
from weightslab import guard_training_context, guard_testing_context

with guard_training_context:
    ...                                    # one training step
with guard_testing_context, torch.no_grad():
    ...                                    # one eval step
```

Skip this and pause/resume and train/test stat separation break. Framework
variants:
- **Lightning:** wrap the body of `training_step`/`validation_step` — no manual loop.
- **Ultralytics mixin:** entered/exited manually (`guard.__enter__()`/`__exit__(None,None,None)`)
  across `on_train_batch_start`/`_end` callback pairs (§3.9).

Use `model.get_age()` (steps actually trained, survives checkpoints) for
step-based cadence, not a raw loop counter.

### 3.6 Reactive signals & loss-shape classification

```python
@wl.signal(name="sig/entropy", subscribe_to="loss_sample", batched=True)
def entropy(b): ...                        # b.logits, etc. → per-sample values

@wl.signal(name="sig/hardness", inputs=["loss_sample", "sig/entropy"], batched=True)
def hardness(loss_vals, entropy_vals): ...
```

- `subscribe_to=` fires reactively when that signal saves (push); `inputs=[...]`
  pulls named signals as args and can chain off other `@wl.signal` outputs.
- Define before `wl.serve()`/`wl.start_training()` — module scope or inline in `main()`.
- `@wl.signal_classifier(signal=<loss_signal>)` overrides the built-in 6-way
  loss-shape classifier (`monotonic/plateaued/Flat_high/high_variance/U_Shape/Spiked`)
  for that signal, surfaced as categorical `tag:loss_shape` — no manual tagging
  needed. Rebind at runtime: `wl.signal_classifier(signal=name)(fn)`.
- No custom classifier needed? Pass `loss_shape_signal=<name>` to
  `wl.write_dataframe(...)` (§3.7) to compute the built-in tag at dump time.

### 3.6b Live 3-D projection (parametric UMAP) — beta

On by default, no code: `wl.watch_or_edit(model, flag="model")` hooks the
**input of the last parameterised layer** (last `nn.Linear`, else last conv —
i.e. the representation feeding the head, never its class-logit output), trains a small `features → R³`
encoder on the UMAP objective alongside your model, and writes
`signals//umap_{x,y,z}` per sample. Features are detached and the encoder has
its own optimizer — it cannot perturb training. Studio shows a **Projection**
board (3-D scatter, zoom = server-side level-of-detail, click/lasso selection →
`sample_id` filter on the data board).

- Off: `WEIGHTSLAB_PROJECTION=0` (removes the hook; zero cost; wins over any
  keyword), or `wl.watch_or_edit(model, flag="model", projection=False)` per model
  (also removes an earlier model's hook — one projection per process).
- Steer: `projection={"layer": "backbone.fc", "every_n_steps": 20, "min_dist": 0.05}`;
  a string is shorthand for the layer (`projection="backbone.fc"`). Keys:
  `layer, every_n_steps, out_dim, n_neighbors, graph_size, inner_steps, lr,
  min_dist, spread, repulsion_strength, signal_prefix` — each overrides its env var.
- **Bring your own** (t-SNE, umap-learn, PCA…): `wl.save_projection_coords(coords,
  batch_ids=ids, prefix="tsne")` with `(N, 2|3)` coords, or let WeightsLab collect
  the features: `wl.project_dataset(model, loader, method=TSNE(n_components=3))`
  (`method` = anything with `fit_transform`, or a callable `(N,F) -> (N,2|3)`; prefix
  defaults to the method's name). Any time — e.g. at `model.get_age() == 500`.
  Refused: the prefix `umap` while the built-in runs, shapes other than 2/3 columns.
  Not counted as "seen" (no `nb_seen`/`last_seen` bump). The board's picker lists it.
  The picker shows only REGISTERED prefixes (`<root_log_dir>/projection/prefixes.json`,
  written by every WeightsLab projection writer), so hand-written `tsne_x` signals via
  `save_signals` do not appear — use `save_projection_coords`. No registry file
  (an older run) ⇒ every `_x`/`_y` column pair is offered.
- Live coverage: every training batch is buffered (graph = the last `graph_size`
  samples) and placed with the current encoder between fits, so all samples get
  coordinates each epoch. Nothing is drawn before the first fit.
- From the Studio notebook: a cell can read the live model and call
  `wl.save_projection_coords`; running a cell PAUSES training first (and it stays
  paused until Play). From the script: `wl.pause_training()` (e.g. at convergence).
  Examples: `examples/Usecases/wl-fashion-mnist-umap` (built-in, live),
  `examples/Usecases/wl-fashion-mnist-custom-projection` (converge → pause from code
  → notebook-written t-SNE → board) and `examples/PyTorch/wl-fashion-mnist-umap`
  (1k steps with the live UMAP → reload the checkpoint → discard the lowest-loss
  samples → your own 2-D PCA → compare).
  `project_dataset` sweeps the WHOLE loader (a tracked loader mid-epoch is restarted),
  never ages the model, and returns `sample_ids` aligned with the features your `method` got.
- Studio: with nothing to draw the board shows an orange "No projection found"
  ribbon with the backend's reason (not fitted yet / stopped / off / other prefixes).
- Checkpoints: the encoder is saved beside every checkpoint
  (`models/<hash>/projection/<ckpt>.pt`) and restored WITH it — on a restart's
  auto-load too, even though the projection attaches after the weights load. A
  checkpoint older than the first fit resets the layout; an architecture restore
  re-hooks the same layer (by name) on the new model object.
- Failure contract: never raises into training. A failed fit warns once and
  retries; 5 in a row turn it off for the run (`stats()["disabled_reason"]`);
  NaN/inf features are skipped (encoder never goes NaN); bad options → warning,
  model still wrapped.
- Works for every supervised task — it only needs a forward pass plus a
  per-sample write carrying `batch_ids` (a `flag="loss"` criterion **or** a
  direct `wl.save_signals`). Detection/segmentation `per_instance=True` is
  handled: the projection gets the sample-level ids, one point per image.
- Eval batches are placed but never fit on (no eval leakage into the layout).
- Fully dynamic: layer, reduction, feature width and device are all discovered
  from the first batch. A live architecture edit (prune/grow) rebuilds the
  encoder — the cloud re-lays-out, `stats()["rebuilds"]` counts it.
- Debug: `wl.projection.get_tracker().stats()` (`enabled, layer, fits, failures,
  skipped_nonfinite, disabled_reason, …`). `fits == 0` while training means
  the auto-picked layer never ran — pass `projection={"layer": ...}`.
- **Wrong layer after the fact?** `wl.project_dataset(model, loader, layer="backbone.layer3",
  prefix="umap_layer3", epochs=20)` re-projects offline from a restored checkpoint —
  no training step, weights/mode untouched. Different `prefix` values coexist as
  separate columns; the board's picker (fed by `available_prefixes`) switches between them.
- Full page: `weightslab/docs/projection.rst`; example:
  `examples/Usecases/wl-parametric-umap/`.

### 3.7 Persisting & inspecting history

- `wl.write_history()` / `wl.write_dataframe(path=, format="csv", columns=[...], loss_shape_signal=)` —
  dump the ledger; `columns=` filters groups (e.g. `["signals","tags"]`). Call
  periodically in long loops and once at the end.
- `wl.drain_signals()` — force-flush async signals before reading them back
  (dataframe export, or a `GetDataSamples` call right after training).
- `wl.query_signal_history(...)` / `query_sample_history(...)` / `query_instance_history(...)` —
  programmatic readback.

### 3.8 Tagging & filtering samples

`wl.tag_samples(...)`, `wl.register_categorical_tag(...)`/`set_categorical_tag(...)`
(multi-value, predefined categories — boolean tags are separate),
`wl.discard_samples(...)`, `wl.get_samples_by_tag(...)`, `wl.get_discarded_samples(...)`.
The automatic `tag:loss_shape` tag (§3.6) uses these same primitives.

### 3.9 Which example to copy

| Integrating... | Mirror | Notes |
|---|---|---|
| Plain PyTorch loop (classification) | `PyTorch/wl-classification` | Simplest pattern, manual loop in `main()`. |
| Detection (2D boxes) | `PyTorch/wl-detection` | `task_type="detection"`, `per_sample`/`per_instance`, custom `collate_fn`, decoded preds passed for overlays. |
| Segmentation | `PyTorch/wl-segmentation` | `task_type="segmentation"`, masks as list-of-tensors. |
| LiDAR detection (2D/3D) | `Usecases/wl-{2d,3d}-lidar-detection` | `task_type="detection_pointcloud"`; 3D adds `render_thumbnail_2d`. |
| Tabular / feature vectors | `PyTorch/wl-fraud-detection` | No `task_type`; `preload_labels=True, preload_metadata=True`; see §3.10 for a headless verification script. |
| Embedding / clustering | `PyTorch/wl-clustering` (+ `face/model.py`) | `watch_or_edit` calls live inside the model wrapper, not `main.py`; open-ended loop. |
| Paired/contrastive samples, group-level signals | `PyTorch/wl-image-generation` | `wl.save_group_signals`; dataset emits 2 rows per item via a `uids` metadata key. |
| Reactive signals / custom loss-shape tagging | `Usecases/wl-classification-signals_shape_classification`, `Usecases/ws-signals-mnist` | §3.6; the latter is the minimal variant with no custom classifier. |
| PyTorch Lightning | `Lightning/wl-classification` | Same `watch_or_edit` calls as plain PyTorch; guards wrap `training_step`/`validation_step` bodies; `Trainer(log_every_n_steps=0, enable_checkpointing=False, logger=False)`. |
| Ultralytics YOLO (detect/segment) | `Ultralytics/wl-detection` | Don't call `watch_or_edit` for model/optimizer/data/loss/metric — pass `trainer=wl.WLAwareTrainer` (or `wl.WLAwareSegmentationTrainer`) to `YOLO(...).train(...)`. It wires everything via UL callbacks; you only watch the run config as `flag="hyperparameters"`. |

### 3.10 Verifying an integration headlessly

Watch model/optimizer/data/loss/metrics, `wl.serve(serving_grpc=True, grpc_port=...)`
(add `serving_ui=False`, or set `WEIGHTSLAB_SERVE_UI=0`, so it opens no browser),
`wl.start_training()`, run real steps inside the guard contexts,
`wl.drain_signals()`, then assert on `wl.write_dataframe(..., format="csv")`
columns or a raw gRPC `GetDataSamples` call's `raw_data.type` (e.g. `"vector"`
for tabular). Plain script, not pytest — `python verify_integration.py`
(`PyTorch/wl-fraud-detection/verify_integration.py`).

---

## 4. Configuration (environment variables)

Authoritative reference: `weightslab/docs/configuration.rst`. High-signal ones:

**Backend:**

| Variable | Default | Why |
|---|---|---|
| `WEIGHTSLAB_LOG_LEVEL` | `INFO` | **Terminal only**; `DEBUG` for detail (`WATCHDOG` level sits between WARNING/ERROR). |
| `WEIGHTSLAB_LOG_FILE_LEVEL` | *(unset = all)* | The session log file (`<root_log_dir>/weightslab_logs/`) keeps every record whatever the terminal shows; set this to cap the file too. |
| `WEIGHTSLAB_TQDM_LOG_INTERVAL` | `30` | Seconds between snapshots of live `tqdm` bars into the log (`0` disables); tqdm never goes through `logging`. |
| `GRPC_BACKEND_HOST`/`PORT` | `0.0.0.0`/`50051` | Backend gRPC bind address. |
| `WEIGHTSLAB_SERVE_UI` | `1` | `0` stops `wl.serve()` serving/opening Weights Studio itself, no code change (CI, sweeps). |
| `GRPC_TLS_ENABLED` | `0` | TLS on the gRPC socket; set to `1` automatically when certs are found, `0`/`false` forces plaintext. |
| `GRPC_TLS_REQUIRE_CLIENT_AUTH` | `0` | mTLS; must match what `weightslab start` presents. |
| `WEIGHTSLAB_CERTS_DIR` | `~/.weightslab-certs` | Cert lookup — single source of truth; falls back to `~/.weightslab-certs` when unset/relative/without certs. |
| `GRPC_AUTH_TOKEN` | unset | Optional token auth on top of mTLS. |
| `GRPC_MAX_MESSAGE_BYTES` | `268435456` | Raise if large tensors/images fail to transfer. |
| `WEIGHTSLAB_DISABLE_WATCHDOGS` | `0` | Set `1` when breakpoint-debugging (§5). |
| `WEIGHTSLAB_PROJECTION` | on | Live 3-D parametric-UMAP projection (beta). `0`/`false`/`no`/`off` removes the hook entirely. Also `_EVERY` (50), `_DIM` (3), `_NEIGHBORS` (15), `_GRAPH` (512, kNN graph buffer). |
| `GRPC_WATCHDOG_STUCK_SECONDS` | `60` | Lock/RPC stuck threshold + lock-acquire timeout. |

**Frontend — runtime `window.*` globals (injected when the UI server starts — `weightslab start` or `wl.serve()`; restart+reload to apply):**

| Variable | Default | Why |
|---|---|---|
| `WS_SERVER_HOST`/`PORT`/`PROTOCOL` | `localhost`/`8080`/`http` | How the browser reaches the server — #1 connection knob. |
| `WS_HISTOGRAM_MAX_BINS` | `512` | Metadata histogram bar cap. |
| `BB_THUMB_RENDER` | `10` | Max boxes per thumbnail, per overlay (GT/PRED independent). |
| `BB_MODAL_RENDER` | `100` | Max boxes per modal image, per overlay. |
| `ENABLE_PLOTS` | `1` | `0` removes plots board + Signals card. |
| `ENABLE_DATA_EXPLORATION` | `1` | `0` removes data grid + metadata panel. |
| `ENABLE_HYPERPARAMETERS_OPTIMIZATION` | `1` | `0` makes HP inputs read-only, stops HP poll. |
| `ENABLE_AGENT` | `1` | `0` removes agent chat bar. |
| `ENABLE_NOTEBOOK` | `1` | `0` removes the notebook (shared in-process kernel against the live experiment; persisted as `notebook.ipynb`; `>`-prefixed cells ask the agent for code). |
| `ENABLE_MODELING` | `1` | `0` removes the Main / Modeling tabs and the Modeling tab (model graph, activations, layer edits). |
| `ENABLE_TUTORIAL` | `1` | `0` removes the new-user tour (notice → YouTube popup → MNIST Colab; header Tour button). `TUTORIAL_VIDEO_URL` / `TUTORIAL_COLAB_URL` override the video / notebook. |

`VITE_*` vars are build-time (need a frontend rebuild); `WS_*`/`BB_*`/`ENABLE_*`
are runtime (need only restart + reload). `ENABLE_*` default on; `0`/`false`/`no`/`off` disables.

---

## 5. Troubleshooting

**Sample grid empty / "failed to fetch" / gRPC errors.** Check in order: (1)
backend serving on `0.0.0.0:50051`; (2) UI server (`wl.serve()`'s own or
`weightslab start`) running, browser reaches `:8080` (or the printed port); (3)
TLS mismatch — a separate `weightslab start` and the backend each enable TLS when
they find certs, so both must see the same `WEIGHTSLAB_CERTS_DIR` (or drop TLS on
both: `weightslab start --no-certs`, `GRPC_TLS_ENABLED=0`); `wl.serve()`'s own
UI always matches the backend.

**`weightslab se` hangs with no output (Windows).** Only on the WSL path
(`--force-ubuntu`, or the fallback after PowerShell fails): a stuck WSL distro
blocks forever (output captured, no timeout). `wsl -e echo ok` hangs too →
`wsl --shutdown`, or drop `--force-ubuntu`.

**Env var change not taking effect.** `VITE_*` → rebuild frontend.
`WS_*`/`BB_*`/`ENABLE_*` → restart `weightslab start` (or the training script,
for `wl.serve()`'s UI) + reload tab.

**Grid flashes empty on auto-refresh.** Refreshes now skip while a
`GetDataSamples` fetch is in flight (`isFetchInProgress()` in
`weights_studio/src/grid_data/gridDataManager.ts`) — confirm your build has this guard.

**Detection overlays slow/cluttered.** Cap with `BB_THUMB_RENDER` /
`BB_MODAL_RENDER` (GT and PRED capped independently; render-only, no data dropped).

**Training hangs; `RESOURCE_EXHAUSTED`; server "restarts".** A watchdog flags
locks/RPCs held past `GRPC_WATCHDOG_STUCK_SECONDS` (60s) and restarts the gRPC
server after repeated unhealthy polls. Debugging with breakpoints that
intentionally exceed this? Set `WEIGHTSLAB_DISABLE_WATCHDOGS=1`.
`RESOURCE_EXHAUSTED` = a handler couldn't get the lock in time — find what's holding it.

**Pause/resume broken, or train/test stats mixed up.** Train/eval step isn't
wrapped in `guard_training_context`/`guard_testing_context` — see §3.5.

**Modeling tab: "Connections are approximate" / prune & add greyed out.**
The graph's edges come from one traced forward pass on a real sample (first
sample of a loader, else `dummy_input`, else `input_shape`). The banner means no
input could be built or the forward failed (message shown); for unusual batch
layouts register `set_modeling_inputs_fn` (see §3). Prune / add (and per-neuron
freeze) need `compute_dependencies=True`; freeze, reset and perturb work anyway.
Prune / add missing on ONE layer: its neurons cannot change (the model output,
an embedding's vocabulary, an op the neuron graph does not follow);
`model.neuron_edit_blocker(layer_id)` gives the reason. "the model does not run
after this prune": the forward hard-codes a size (`view(B, T, 4, 8)`,
`split(self.n_embd)`) -- write `view(B, T, n_head, -1)` / `chunk(3)`.
A conv/linear neuron's "dead" verdict is read at the ReLU it feeds (the
inspector says which), since its own output is signed. An add / prune writes
nothing at edit time: the architectures on both sides of the edit are saved
when training resumes (the pre-edit one waits in memory, so restoring an older
checkpoint before resuming still works). "Fired" is relative: a
channel fires on a sample when its largest |value| exceeds 1e-6 x the layer's
largest |value| on it (an untrained net whose whole signal sits at 1e-6 scale
is not "dead"; exact zeros always are).

**Large weights/images fail to transfer.** Raise `GRPC_MAX_MESSAGE_BYTES`.

**Agent bar says unconfigured.** Backed by a local OpenCode server
(`OPENCODE_URL`, default `http://127.0.0.1:4096`), auto-started on first use.
`/init` from the UI (then `/model`, `/reset`). See `docs/agent.rst`, `docs/weights_studio.rst`.

**Agent says it "cannot run code."** It has bash/read/write/edit tools rooted
at this workspace directory (the frontend sends no `tools` restriction) — a
model claiming otherwise is declining to call a tool it actually has, not
reporting a real limitation. Ask it directly and concretely: "use your bash
tool to run `python <script>.py` and show me the output" tends to unstick
this; if it persists, try a different model — tool-use reliability varies a
lot between them, and this is a model-behavior gap, not something to work
around here.

---

## 6. Where things live

**Backend (`weightslab/weightslab/`):**
- `src.py` — public verbs (`watch_or_edit`, `serve`, `keep_serving`, `tag_samples`, `query_*`, decorators), re-exported from `__init__.py`.
- `trainer/services/` — `experiment_service.py` (gRPC servicer) → `{model,data,agent}_service.py`; `data_image_utils.py` (preview/mask encoding).
- `components/` — `global_monitoring.py` (locks, `guard_*`, pause), `checkpoint_manager.py`, `evaluation_controller.py`.
  `model_representation.py` -- Modeling tab: traced graph, representation sessions, layer edits.
  `model_comparison.py` -- Modeling tab: compare A vs B (pair: activation-map distance; group: per-neuron Cohen's d).
  Transformers: residual adds as "+" nodes, attention maps per head, q/k/v head groups, token previews, per-neuron freeze on any layer (`FrozenRows`).
  Neuron prune / add on any model: `weightslab/utils/neuron_graph.py` (`NeuronEditor`, built by `compute_dependencies=True`) -- couplings traced from one forward (residuals, concatenations, flatten, heads, groups, chunks, tied weights), edits verified by re-running the example and rolled back otherwise; model outputs stay fixed. Tests: `tests/model/test_neuron_graph.py`, `test_modeling_zoo.py`, `test_dependency_patterns.py`.
  "Why do these fail?": `weightslab/components/failure_analysis.py` (`FAILURES`, RPCs Start/Get/AnswerFailureAnalysis) -- a guided session over failing samples (check, look-alikes, compare with a shuffled baseline, eval-only silencing test, explain, tags + gated repair), asking before each step unless automatic; the Studio shows it in the Agent Window's "Why fail?" tab. `PauseController.hold()` refuses resume while a repair trains the live weights. Per task (`components/failure_tasks.py`): classification (right / wrong), segmentation (image IoU), detection (box F1; boxes from torchvision dicts, `[x1, y1, x2, y2, class, conf]` rows or `set_failure_boxes_fn` / `model.wl_failure_boxes`), language models (next-token accuracy), else the `flag="loss"` per-sample loss ranked against train / val; force with `set_failure_task`, repair loss via `set_failure_loss_fn` / `model.wl_failure_loss`. Tests: `tests/model/test_failure_analysis.py` (a planted shortcut the analysis must find and repair) and `tests/model/test_failure_tasks.py` (scores per task; planted seg / det / LM sessions).
- `data/` — `dataframe_manager.py`, `data_samples_with_ops.py`, `sample_stats.py`, H5 storage (`h5_dataframe_store.py`, `h5_array_store.py`, `array_proxy.py`).
- `backend/` — `ledgers.py` (`GLOBAL_LEDGER`), `logger.py`, `audit_logger.py`, `cli.py`.
- `projection/parametric_umap.py` — live 3-D projection (§3.6b): feature hook, UMAP encoder, coordinate write-back, checkpoint pairing; `projection/custom.py` — user projections (`save_projection_coords`); served by `trainer/services/projection_service.py` (`GetProjection`).
- `security/` (`CertAuthManager`), `proto/`, `docs/`.
- `integrations/ultralytics/` — `WLAwareTrainer`/`WLAwareSegmentationTrainer` (§3.9) — the only wiring done outside a user script.
- `examples/{PyTorch,Lightning,Ultralytics,Usecases}/<usecase>/main.py` (+`config.yaml`, `utils/`) — the integration cookbook (§3); `examples/Notebooks/` mirrors most as notebooks, same wiring; `examples/utils/baseline_models/` is a plain model zoo (only the two `wl-classification` examples use it).

**Frontend (`weights_studio/src/`):**
- `main.ts` — bootstrap, builds grpc-web transport from `WS_SERVER_*`.
- `experiment_service.client.ts`/`experiment_service.ts` — generated client (regen via `npm run generate-proto:data`; don't hand-edit).
- `grid_data/` — grid/modal rendering (`GridCell.ts`, `DataImageService.ts`, `gridDataManager.ts`, `BboxRenderer.ts`, `SegmentationRenderer.ts`, `PointCloudViewer.ts`).
- `projection/` — the Projection board (§3.6b): `ProjectionViewer.ts` (three.js scatter, raycast + lasso picking), `projectionBoard.ts` (toolbar, zoom→refetch); `main_area/projectionResizer.ts` sizes it as a third board.
- `main_area/boardRegistry.ts` + `boardLayout.ts` — the main-area boards. **Adding a board = one `BOARDS` entry** (id, label, selector, title selector) plus a header carrying that title element; drag-to-reorder, stacking and side-by-side rows all come for free. Layout is `string[][]` (rows of board ids) in `main-area-layout-v2`; a row with one board is left unwrapped so the per-board resizers keep working, multi-board rows get a `.board-row` flex wrapper. `boardVerticalResizers.ts` still owns per-board heights/collapse; its old two-section DnD is superseded and unwired.
- `ui/` — `server.py` (HTTP + gRPC-Web proxy), `static/` (bundled SPA), `utils/` (cert scripts, sync-frontend helper).

**Docs:** `weightslab/docs/` — `configuration.rst`, `weights_studio.rst`, `quickstart.rst`, `grpc/`.

---

## 7. For contributors

- Repos sit side by side (`…/weightslab`, `…/weights_studio`) — proto codegen reaches across by relative path.
- Editing the proto is cross-repo: edit `experiment_service.proto`, regenerate Python stubs, run `npm run generate-proto:data` in weights_studio. One-sided edits leave the build broken.
- Tests: backend `python -m pytest weightslab/tests/...`; frontend `npm run test` (vitest); Playwright E2E lives in **weights_studio** (`test:realtime:*`, `test:e2e:*`).
- `main` is the only long-lived branch in both repos (`dev` was removed after 2.0.5); PRs target `main`.
- CI on branches other than `main` only runs with `[force ci]` in the commit message (both repos; weightslab also always runs `v*` release branches).
- TLS/auth in the bundled UI is decided by cert presence under `WEIGHTSLAB_CERTS_DIR` — don't hardcode secure/insecure.
- To make this guide available to pip users, ship it as package data (`weightslab/weightslab/AGENTS.md`) so the §0 skill can find it; the root `AGENTS.md`/gitignored `CLAUDE.md` is the contributor-facing source.
