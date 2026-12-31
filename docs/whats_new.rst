.. _whats-new:

What's New
==========

The last 10 stable releases of WeightsLab, newest first. Each card links to
its full release notes on GitHub, where the complete "What's Changed" commit
list lives.

.. note::

   Only stable releases appear here. Every tag also publishes a
   ``vX.Y.Z.devN`` pre-release to TestPyPI for verification; those are build
   plumbing rather than user-facing changes.

.. tip::

   Upgrade with ``pip install --upgrade weightslab``. Setting up for the first
   time? Start at :doc:`quickstart`.

.. card::
   :link: https://github.com/GrayboxTech/weightslab/releases/tag/v3.0.4
   :class-card: wl-release-card

   .. rst-class:: wl-release-date

   December 31, 2026

   .. rst-class:: wl-release-version

   v3.0.4

   - `PR #359 <https://github.com/GrayboxTech/weightslab/pull/359>`__

     Found by the Studio's Ultralytics browser tests on ``main``, just before 3.0.4
     went to PyPI. The release run was cancelled; nothing was published.

     **Problem**

     Open the Studio before the script has its data, as ``wl.serve()`` does with
     Ultralytics, and the grid could show every cell without its image. Reloading the
     page did not reliably help. The server looks the live data loaders up every 5
     seconds at most.

     *Full description in the pull request.*

   - `PR #357 <https://github.com/GrayboxTech/weightslab/pull/357>`__

     Studio twin: https://github.com/GrayboxTech/weights_studio/pull/179

     **Changes**

     - **1. OpenCode v2 next to v1** (#353, fixes #352)
     - The server's version is detected, and the user's own ``opencode`` comes first;
       the managed version is now 2.6.7.
     - A small change to when the existing UI start ping is sent; see the commit
       message. **2. Runs that wrap only some of hyperparameters, model, data** (#354)
     - Every combination lists, loads, resumes, merges and splits.

     *Full description in the pull request.*

   - `PR #351 <https://github.com/GrayboxTech/weightslab/pull/351>`__

     **Problem**

     With the Projection board following the Data board (Overview), narrowing the Data
     board did not narrow the cloud. A plot's **Highlight Step Batch** (64 samples)
     left the projection unchanged, and the backend logged: ```` GetProjection: Error
     in GetProjection: cannot do a non-empty take from an empty axes.
     projection_service.py respond -> _sample_ids_at -> index.take(rows) IndexError:
     cannot do a non-empty take from an empty axes. ````

     *Full description in the pull request.*

.. card::
   :link: https://github.com/GrayboxTech/weightslab/releases/tag/v3.0.3
   :class-card: wl-release-card

   .. rst-class:: wl-release-date

   December 15, 2026

   .. rst-class:: wl-release-version

   v3.0.3

   Welcome to **WeightsLab v3.0.3**, a patch release on top of v3.0.2 for the
   Projection board, the plots board, and a clean Ctrl+C.
   `` …
   pip install -U weightslab # or: uv pip install -U weightslab --torch-backend=auto
   `` …

   **✨ New**

   - **Projection multi-pick:** Ctrl/Shift/Alt-click points to pick several;
     right-click one to open them in the Data board.

   - **Restore all discarded:** one action in the Studio brings every discarded sample
     back into training.

   - **Your own legend colours:** click a class's swatch in the projection legend to
     choose its colour, right-click for the default. Kept per colour column.


   **🛠 Fixes**

   - **Projection colours stay put when you zoom:** a numeric colour column (e.g.
     train loss) is coloured over its range across all samples, so zooming in no
     longer re-stretches the colours or the legend's min/max.

   - **Clear selection sticks:** lassoed points no longer come back highlighted after
     Clear (a selection from before a reload, or a refresh in flight when you
     clicked).

   - **Projection legend scrolls:** a column with many classes lists them all, in a
     scrollable legend.

   - **Plots board resizes freely:** with no board under it (or the Data board
     minimized), it can grow into the free room instead of stopping at the shared cap.

   - **Merged plots:** no step notes on a merged plot; the merge button's icon is
     centred.

   - **Projection registry under the live root:** projection prefixes are registered
     under the run's live log directory, so a copied run no longer writes its registry
     into the original folder.

   - **Quiet Ctrl+C:** stopping a script no longer prints "cannot schedule new futures
     after shutdown" from the gRPC thread, an IPython exit traceback, or (Windows)
     ``forrtl: error (200)``. Main PR: `#350
     <https://github.com/GrayboxTech/weightslab/pull/350>`__, with the Weights Studio
     changes (#174) bundled in the package.

.. card::
   :link: https://github.com/GrayboxTech/weightslab/releases/tag/v3.0.2
   :class-card: wl-release-card

   .. rst-class:: wl-release-date

   December 13, 2026

   .. rst-class:: wl-release-version

   v3.0.2

   Welcome to **WeightsLab v3.0.2**, a patch release on top of v3.0.1 for the
   Projection board's **Overview** (follow the Data board).
   `` …
   pip install -U weightslab # or: uv pip install -U weightslab --torch-backend=auto
   `` …

   **🛠 Fixes**

   - **Overview follows a filtered subset whole:** with a filter narrowing the Data
     board (a column filter, a query, or the agent), Overview now draws every sample
     of the subset, not only the page of it on screen. With no filter, or a sort only,
     it still follows the page as you scroll; **Reset view** brings it back to the
     page.

   - **Overview in list view:** it drew the few cells the hidden tile grid had laid
     out instead of the list's rows (e.g. 6 points for a 17-row batch). It now draws
     exactly the rows the list shows.

   - New backend tests pin the contract the Studio relies on (``follow_view`` with no
     sample ids on a filtered view returns the whole subset), and the Studio docs now
     say what Overview draws in each case. Main PR: `#349
     <https://github.com/GrayboxTech/weightslab/pull/349>`__, with the Weights Studio
     fix (#173) bundled in the package.

.. card::
   :link: https://github.com/GrayboxTech/weightslab/releases/tag/v3.0.1
   :class-card: wl-release-card

   .. rst-class:: wl-release-date

   December 4, 2026

   .. rst-class:: wl-release-version

   v3.0.1

   Welcome to **WeightsLab v3.0.1**, a patch release on top of v3.0.0. Every use case
   (classification, segmentation, detection, 2D / 3D LiDAR detection, LLM pre-training
   and SFT) was run from the PyPI 3.0.0 package; this release fixes what a new user
   met on the way.
   `` …
   pip install -U weightslab # or: uv pip install -U weightslab --torch-backend=auto
   `` …

   **🛠 Fixes**

   - **Examples run on any machine:** the classification, segmentation, 3D LiDAR and
     fashion-mnist-signals configs no longer carry a developer's ``root_log_dir``;
     empty means a new temp directory (set a path to keep runs). The segmentation
     notebook reads its optional local dataset from ``WL_BDD_DATA_ROOT``, else
     downloads it as before.

   - **No more ERROR on a first run:** "Experiment hash … not found in manifest" was
     logged when a new run looked for its own, not yet saved, checkpoints. It is now a
     debug message; a truly unknown hash (e.g. a restore with a wrong id) still logs
     an error.

   - **Agent config:** the agent no longer tries to open a directory as its config
     file ("Permission denied" warning at start-up).

   - New release-hygiene tests keep machine paths out of the shipped examples. Main
     PR: `#346 <https://github.com/GrayboxTech/weightslab/pull/346>`__

.. card::
   :link: https://github.com/GrayboxTech/weightslab/releases/tag/v3.0.0
   :class-card: wl-release-card

   .. rst-class:: wl-release-date

   December 3, 2026

   .. rst-class:: wl-release-version

   v3.0.0

   Welcome to **WeightsLab v3.0.0**. This release makes the model itself something you
   can inspect and edit while it trains: a new **Modeling** tab, neuron-level edits on
   any PyTorch model (Hugging Face transformers and diffusers included), and a guided
   **"Why do these fail?"** analysis that can propose a repair.
   `` …
   pip install -U weightslab # or: uv pip install -U weightslab --torch-backend=auto
   pip install -U "weightslab[transformers]" # with Hugging Face transformers support
   `` …

   **Highlights**


   **🧠 Modeling tab (beta)**

   - **Architecture graph** traced from one real forward pass (no torch.fx), with
     encoder / bottleneck / decoder / head groups and residual ``+`` nodes.

   - **Model Representation:** run selected samples or a tag through the model. You
     get per-layer activation stats, activation maps, silent neurons and attention
     maps per head.

   - **Training overview:** one live card per weighted layer, plus weights and neurons
     cards. They refresh while training runs.

   - **Layer edits on any layer:** freeze, unfreeze, reset and perturb, plus
     per-neuron freeze.

   - **Neuron prune / add on any model** (``compute_dependencies=True``): an edit
     follows every index of a neuron through the model, including residuals, heads,
     concatenations and tied weights. If the model no longer runs afterwards, the edit
     is rolled back.

   - **Compare A vs B:** two samples or two groups, with a per-layer divergence
     profile, A | B | A − B maps, and the neurons that fire only on A or only on B.

   - Every model edit starts a new, noted run. Restoring a checkpoint gives the old
     run back its own architecture and weights.


   **🤗 Hugging Face transformers & diffusers**

   - Raw ``PreTrainedModel``s work as they are. 24 families are tested, including
     GPT-2, Llama, Qwen, Mistral, Mixtral (MoE), Gemma, Phi, BERT, T5, Whisper, ViT,
     Swin and CLIP.

   - **Prune / add** works on whole attention heads and KV groups (GQA), MLP neurons,
     embeddings, norms, GPT-2 ``Conv1D`` and MoE experts. ``set_tokenizer`` shows
     tokens as text.

   - **diffusers UNet / DiT:** GroupNorm groups, tied ``to_q`` / ``to_k`` / ``to_v``
     and width attributes all follow an edit.

   - New ``transformers`` extra, and new HF / diffusers models in the baseline zoo.


   **🔍 Why do these fail?**

   - Right-click a selection or a tag, then open the Agent Window's **Why fail?** tab.
     The analysis runs check → look-alikes → compare → test → explain → fix.

   - It works for classification, segmentation, detection, language models, or any
     per-sample loss.

   - Repair candidates are fine-tuned from the current weights. One is applied only if
     it passes a gate: it must fix held-out failures, keep accuracy and flip few
     samples.


   **📊 Data & Studio**

   - **Language models:** targets and predictions are shown as text, not masks.

   - **Paired prediction diagnostics** and a controlled model-editing example (#311).

   - **Main / Modeling tabs** under the agent bar; boards can move between tabs.

   - **List and grid:** text samples are shown as text, columns are resizable, and
     filled or borders-only GT / Pred overlays apply to 2D, BEV and 3D boxes.

   - **Colab → local Studio** over Tailscale (VPN), and a tiny Shakespeare example
     with the three LLM training steps (pre-training, SFT, RL).


   **🛠 Fixes**

   - The sample modal's **GT / Pred / 3D** buttons were missing; they show again.

   - Detection boxes follow the filled / borders-only style in 2D, BEV and 3D, and
     class 0 is enabled by default on detection datasets.

   - Restoring a checkpoint after a structural edit gives the old run back its own
     weights.

   - MoE experts are editable on builds without ``torch._grouped_mm`` (transformers'
     ``grouped_mm_fallback``). Main PR: `#345
     <https://github.com/GrayboxTech/weightslab/pull/345>`__ · Studio side:
     `weights_studio#172 <https://github.com/GrayboxTech/weights_studio/pull/172>`__

.. card::
   :link: https://github.com/GrayboxTech/weightslab/releases/tag/v2.0.5
   :class-card: wl-release-card

   .. rst-class:: wl-release-date

   November 23, 2026

   .. rst-class:: wl-release-version

   v2.0.5

   - `PR #334 <https://github.com/GrayboxTech/weightslab/pull/334>`__

     **Summary**

     - Release 2.0.5: ``dev`` → ``main``. ``dev`` now holds #333 (the ``v2.0.5--fx``
       release branch: #326, the release CI changes and the fixes below), on top of
       what ``dev`` already had since 2.0.4. A pre-release of this content is on
       TestPyPI: tag ``v2.0.5.dev1``, version ``2.0.5.dev1310346532``, with the
       weights_studio UI of the same release. **Merge and split runs** (#326, issue
       #302)
     - Two or more runs become one run, but only if no two of them trained the same
       step.

     *Full description in the pull request.*

.. card::
   :link: https://github.com/GrayboxTech/weightslab/releases/tag/v2.0.4
   :class-card: wl-release-card

   .. rst-class:: wl-release-date

   November 19, 2026

   .. rst-class:: wl-release-version

   v2.0.4

   - `PR #316 <https://github.com/GrayboxTech/weightslab/pull/316>`__

     **Summary**

     - Release 2.0.4: ``dev`` → ``main``. Two changes since 2.0.3. **Viewer over a
       root of experiments** (#315)
     - When ``root_log_dir`` points at a folder that holds several experiments, the
       Studio opens the most recent one without creating a new experiment.
     - Every run under the root is listed, and any run's last state can be loaded from
       the UI: signals, predictions, ground truth and data frame.
     - In code: ``wl.load_experiment(...)``, and ``@wl.on_experiment_load`` for hooks
       that run after a load.

     *Full description in the pull request.*

.. card::
   :link: https://github.com/GrayboxTech/weightslab/releases/tag/v2.0.3
   :class-card: wl-release-card

   .. rst-class:: wl-release-date

   October 20, 2026

   .. rst-class:: wl-release-version

   v2.0.3

   - `PR #312 <https://github.com/GrayboxTech/weightslab/pull/312>`__

     **Summary**

     This PR adds learned 2D/3D projections during training so model representations
     can be explored live in the Studio. By default, it uses a parametric UMAP trained
     alongside the model, allowing the projection to track representation changes as
     training progresses and to embed new samples without refitting. The projection
     can be configured per model, turned off when needed, and rendered alongside
     training progress in the Studio.

     *Full description in the pull request.*

.. card::
   :link: https://github.com/GrayboxTech/weightslab/releases/tag/v2.0.2
   :class-card: wl-release-card

   .. rst-class:: wl-release-date

   October 1, 2026

   .. rst-class:: wl-release-version

   v2.0.2

   - `PR #306 <https://github.com/GrayboxTech/weightslab/pull/306>`__

     **Summary**

     - Improve experiment-view synchronization to operate incrementally instead of
       rebuilding the full dataset.
     - Reduce H5 update overhead and lock duration for large experiments.
     - Improve error reporting for failed synchronization and view-building
       operations.
     - Prevent training logs and tqdm output from appearing in unrelated notebook
       cells.
     - Fix communication issues caused by process-wide stdout/stderr redirection.
     - Fix the 'weightslab se' command for certificate generation.

     *Full description in the pull request.*

   - `PR #287 <https://github.com/GrayboxTech/weightslab/pull/287>`__

     **Summary**

     - add a versioned, JSON-serializable model graph and per-layer/per-neuron
       inspection API
     - add validated dependency-aware helpers for add, prune, freeze, unfreeze, reset,
       and perturb operations
     - make freeze/unfreeze idempotent at the public API boundary
     - document the model graph ontology, dependency types, and editing workflow
     - add regression coverage for graph serialization, live structural edits, frozen
       state, and invalid targets

     *Full description in the pull request.*

.. card::
   :link: https://github.com/GrayboxTech/weightslab/releases/tag/v2.0.1
   :class-card: wl-release-card

   .. rst-class:: wl-release-date

   August 26, 2026

   .. rst-class:: wl-release-version

   v2.0.1

   - `PR #300 <https://github.com/GrayboxTech/weightslab/pull/300>`__

     UI Fixes and upgrade docs

   - `PR #299 <https://github.com/GrayboxTech/weightslab/pull/299>`__

     Add Opencode binary forgotten in v2


----

`Every release on GitHub → <https://github.com/GrayboxTech/weightslab/releases>`__

.. This page is generated. CI (.github/workflows/release.yml) refreshes it
.. after every stable release; to refresh it by hand:
..     python docs/_scripts/update_whats_new.py
.. Last generated: 2026-12-31
