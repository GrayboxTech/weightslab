Notebook integrations
---------------------

Google Colab (cloud)
~~~~~~~~~~~~~~~~~~~~

Training runs in Colab; Weights Studio runs on your own machine and reaches
the Colab backend over **Tailscale**, a free private VPN (no time limit,
nothing exposed on the internet):

1. One-time: install Tailscale on your machine, create a reusable, ephemeral
   auth key, and store it as the Colab secret ``TS_AUTHKEY``.
2. In Colab, start the backend and run the notebook's **Connect your machine
   over Tailscale** cell. It prints the Colab machine's Tailscale address.
3. On your machine: ``weightslab start --backend-host <that address>``, then
   open http://localhost:8080 and control the remote run in real time.

Colab-side startup (inside notebook):

.. code-block:: python

   import weightslab as wl

   # Starts the gRPC backend on 0.0.0.0:50051 (reachable over Tailscale).
   wl.serve(serving_grpc=True)

   # Keep backend available while you interact from local Studio
   wl.keep_serving()

Local machine flow:

.. code-block:: bash

   weightslab start --backend-host 100.101.102.103   # the address printed in Colab

Full guide, including the Colab cell and troubleshooting:
:ref:`studio-vpn`.

A public raw-TCP tunnel still works as an alternative
(``wl.serve(serving_grpc=True, serving_bore=True)`` then
``weightslab tunnel bore.pub:<port>`` locally), but the free ``bore.pub``
relay has regular outages and anyone who finds the address can reach the
backend. See :ref:`studio-tunnel` and :doc:`user_commands`.

Local Jupyter Notebook
~~~~~~~~~~~~~~~~~~~~~~

From the Studio landing page (no backend connected), you can bootstrap or reopen
a local notebook workflow. This runs as a standalone local Jupyter server
process.

In-training notebook (UI embedded)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When a backend is connected, Studio can open its embedded notebook panel. This
notebook runs inside the training process and sees live objects directly
(``df``, model, optimizer, checkpoints).

Python code execution in cells:

.. code-block:: python

   import matplotlib.pyplot as plt

   # Explore available signal columns
   signal_cols = [c for c in df.columns if c.startswith("signals")]
   print(signal_cols[:10])

   # Example: quick stats for loss-like columns
   loss_cols = [c for c in signal_cols if "loss" in c.lower()]
   print(df[loss_cols].describe().T[["mean", "std", "min", "max"]])

   # Example: plot recent values for the first available loss-like signal
   if loss_cols:
       c = loss_cols[0]
       recent = df[c].dropna().tail(200)
       plt.figure(figsize=(8, 3))
       plt.plot(recent.values)
       plt.title(f"Recent values for {c}")
       plt.xlabel("Recent samples")
       plt.ylabel("Signal value")
       plt.grid(alpha=0.25)
       plt.show()

Agent query cells (``>`` prompts):

.. code-block:: text

   > Generate Python code to plot training loss statistics over the last 200 samples
   > including mean, std, min, max, and one line chart.

The assistant writes the code into the cell; then you run that generated code as
a normal Python cell.

See the "Integrated Notebooks" section of :doc:`weights_studio_ui/index`.
