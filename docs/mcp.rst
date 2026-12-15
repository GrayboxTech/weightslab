MCP Server (Claude Code, Cursor...)
====================================

``weightslab mcp`` exposes a running experiment to any
`Model Context Protocol <https://modelcontextprotocol.io>`_ client, such as Claude
Code, Claude Desktop or Cursor. The agent in that client can read the hyperparameters,
the training curves, the samples and the model while training runs.

It is a gRPC client of the experiment, like ``weightslab start``. It uses the same
backend address, TLS certificates and auth token, and it does not change the
training process.

Install and connect
-------------------

.. code-block:: bash

   pip install "weightslab[mcp]"

   # Claude Code
   claude mcp add weightslab -- weightslab mcp

For other clients, add a stdio server whose command is ``weightslab mcp``:

.. code-block:: json

   {"mcpServers": {"weightslab": {"command": "weightslab", "args": ["mcp"]}}}

The tools are marked read-only (``readOnlyHint``): Claude Code runs them in parallel,
but still asks before calling them. To allow them without a prompt, add
``"mcp__weightslab__*"`` to ``permissions.allow`` in ``.claude/settings.json``.

The client can start the server before the training script runs. The experiment
only needs to be serving (``wl.serve(serving_grpc=True)``) when a tool is called.
When it is not, the tool says so.

Tools
-----

All the tools are read-only.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Tool
     - Returns
   * - ``get_experiment_state``
     - Hyperparameters (learning rate, batch size, ``is_training``, ``model_age``...)
       and the current run.
   * - ``list_runs``
     - Every run of the experiment: hash, name, notes, last checkpoint step.
   * - ``list_signals``
     - Every logged signal with its step range, point count, min and max.
   * - ``get_signal_history``
     - The values of the named signals over training steps, decimated to
       ``max_points`` per curve (at most 1000).
   * - ``list_sample_columns``
     - The per-sample columns: metadata, ``signals//...``, ``tag:...``,
       ``prediction``, ``target``.
   * - ``get_samples``
     - A page of rows (at most 200) from the data view currently shown in Weights
       Studio, in its order, optionally limited to some ``columns``. Images, masks and
       media are left out.
   * - ``get_data_splits``
     - The loaders, e.g. ``train_loader`` / ``test_loader``.
   * - ``get_model_architecture``
     - Layers (type, shapes, parameters, frozen) and the data flow between them.

Read-only means that the tools neither change the experiment nor change what the
user sees in Weights Studio:

- They never call ``ApplyDataQuery``, which replaces the data view shown in the Studio grid.
- They read curves from the stored history. They never use the "new points only"
  mode, which would take those points from the Studio plots.

Configuration
-------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Variable
     - Effect
   * - ``GRPC_BACKEND_HOST`` / ``GRPC_BACKEND_PORT``
     - The experiment to connect to (default ``localhost:50051``).
   * - ``WEIGHTSLAB_CERTS_DIR``
     - Where the TLS certificates are looked up, as for ``weightslab start``. When
       certificates are found, the server dials with TLS and sends the auth token.
   * - ``GRPC_TLS_ENABLED=0``
     - Dial without TLS.

Pass them to the client, for example
``claude mcp add weightslab -e GRPC_BACKEND_PORT=50061 -- weightslab mcp``.

Notes
-----

- The MCP messages are on stdout, so ``weightslab mcp`` writes its log to stderr and
  prints no banner.
- The server only reads the experiment: it cannot start, pause or change training.
  The Weights Studio agent (:doc:`agent`) can make changes.
