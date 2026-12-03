LLM training steps: pre-training, SFT, RL (PyTorch)
===================================================

.. raw:: html

   <div class="wl-eg-page-tags">
     <span class="wl-eg-badge wl-eg-badge--pytorch">PyTorch</span>
     <span class="wl-eg-tag">language model</span>
     <span class="wl-eg-tag">llm</span>
     <span class="wl-eg-tag">sft</span>
     <span class="wl-eg-tag">rl</span>
     <span class="wl-eg-tag">grpo</span>
     <span class="wl-eg-tag">shakespeare</span>
   </div>

**Example:** ``weightslab/examples/PyTorch/wl-shakespeare-llm/``
(``1_pretrain.py``, ``2_sft.py``, ``3_rl.py``, ``common.py``, ``config.yaml``)

**Task:** the three stages every chat LLM goes through, on one
character-level GPT small enough for a laptop. Each step is its own
WeightsLab run, and starts from the model the previous one exported.

.. list-table::
   :header-rows: 1
   :widths: 18 27 30 25

   * - Step
     - Learns
     - Data
     - Loss
   * - 1. Pre-training
     - the language: spelling, words, the layout of a play
     - tiny Shakespeare, windows of 128 characters
     - next character, at every position
   * - 2. SFT
     - to answer prompts
     - prompt / answer pairs built from the play
     - next character, on the **answer only**
   * - 3. RL (GRPO)
     - to write better lines than its examples
     - prompts only, no answers
     - policy gradient on a reward, + KL to the SFT model

Run it::

    cd weightslab/examples/PyTorch/wl-shakespeare-llm
    python 1_pretrain.py     # exports logs/export/pretrain.pt
    python 2_sft.py          # from pretrain.pt, exports logs/export/sft.pt
    python 3_rl.py           # from sft.pt, exports logs/export/rl.pt

Press **Train** in Weights Studio for each step. A step stops at its
``max_steps`` and keeps serving the Studio (Ctrl+C, then the next step);
``autostart: true`` and ``keep_serving: false`` run the three in a row.

Step 2: supervised fine-tuning
------------------------------

Two tasks, written as plain text with two markers added to the alphabet from
step 1 on (so the three steps share one vocabulary):

.. code-block:: text

   <who> Why, such is love's transgression.      ->  ROMEO
   <say> JULIET                                  ->  a line in Juliet's voice

The target is the next character on the answer and ``-100`` (ignored) on the
prompt, so the model learns to answer, not to write prompts. In the Studio
each sample is one pair, shown as its text; ``test_metric/exact`` says whether
the whole answer was right, and the target and prediction read as text.

Step 3: reinforcement learning
------------------------------

For each ``<say> SPEAKER`` prompt the model writes ``group_size`` lines, and
``common.reward`` scores each in [0, 1]: real words of the play (60%; words
of two letters or more, scaled down below four words), a length of 20 to 70
characters (20%), a proper ending (20%). GRPO needs no value network: a line's
advantage is its reward minus its group's mean, over the group's standard
deviation. The loss per prompt is ``-advantage x mean log-probability of the
line + kl_coef x KL(policy || SFT model)``; the KL term stops the policy from
drifting into gibberish that games the reward.

In the Studio each sample is a prompt, with its best line as the prediction,
sortable by ``train_metric/reward``, ``reward_best`` and ``kl``. The plots
``rl/reward``, ``rl/kl`` and the reward's parts (``rl/reward_words``,
``rl/reward_length``, ``rl/reward_ending``) show what the policy learns.

Handing the model over
----------------------

Each step exports ``<export_dir>/<step>.pt`` every ``export_every`` steps and
at the end: the whole module and the alphabet, saved with ``dill`` (a model
wrapped with ``compute_dependencies=True`` holds layer operations plain pickle
cannot save). An architecture edited in the Studio, neurons added or pruned,
carries over to the next step.

Configuration
-------------

``config.yaml``: shared settings first, each step's own under ``steps:``
(``pretrain``, ``sft``, ``rl``) overriding them. The ones to know:
``max_steps``, ``optimizer.lr``, ``export_every``, ``model.*`` (the model's
size, used by step 1), ``top_speakers`` and ``max_line`` (SFT data),
``group_size``, ``max_new``, ``temperature`` and ``kl_coef`` (RL).

See also :doc:`shakespeare_char` for the pre-training step on its own.
