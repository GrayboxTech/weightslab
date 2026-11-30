.. _studio-vpn:

Remote backend over a VPN (Tailscale)
=====================================

Use this when training runs on **another machine** (Google Colab, a cloud VM,
a lab server) and Weights Studio runs on **your own computer**. A VPN puts both
machines on one private network, so the studio reaches the backend directly,
as if it were on your local network.

We recommend `Tailscale <https://tailscale.com>`_:

- **Free** for personal use, **no time limit** (a Colab session still ends when
  Colab stops the runtime).
- **Private.** Only the devices logged in to your Tailscale account can connect.
  Nothing is exposed on the internet, unlike a public tunnel (``bore``, ``ngrok``)
  where anyone who finds the address can reach the backend.
- **Nothing to run in between.** No relay server to keep up, no
  ``weightslab tunnel`` window.

.. note::

   Tailscale is a VPN: it builds an encrypted, peer-to-peer network
   (WireGuard) between your devices. Each device gets a stable private address
   such as ``100.101.102.103``. A machine with no network device of its own,
   like a Colab runtime, can still join in *userspace* mode, which is what the
   notebooks do.

How it fits together
--------------------

.. code-block:: text

   Browser ──> weightslab start (your machine, :8080)
                    │  gRPC over the Tailscale VPN
                    ▼
               wl.serve() backend (Colab / server, :50051)

The UI server (``weightslab start``) runs on your machine and proxies to the
backend's Tailscale address with ``--backend-host``.

One-time setup
--------------

1. **Create a Tailscale account** and install the app on your own machine:
   https://tailscale.com/download. Log in. ``tailscale status`` should list
   your machine.
2. **Create an auth key** for the remote machine at
   https://login.tailscale.com/admin/settings/keys. Tick:

   - **Reusable**, so one key works for every Colab session;
   - **Ephemeral**, so a Colab machine removes itself from your network when
     its runtime stops (no pile of stale ``colab-weightslab-N`` devices).

3. **Store the key in Colab** (optional but convenient): open **Secrets**, the
   key icon in Colab's left bar, add a secret named ``TS_AUTHKEY`` holding the
   key, and allow the notebook to read it. Without it, the notebook asks you
   to paste the key.

Treat the auth key like a password: anyone holding it can add a machine to
your network. Revoke it in the same admin page if it leaks.

On the remote machine (Colab)
-----------------------------

Every example notebook has a **Connect your machine over Tailscale** cell.
Run it any time before or after ``wl.serve(serving_grpc=True)``. It installs
Tailscale, joins your network and prints the command for your machine. In
short, it runs:

.. code-block:: python

   import subprocess, time

   subprocess.run("curl -fsSL https://tailscale.com/install.sh | sh", shell=True, check=True)
   # Colab has no TUN device: run Tailscale in userspace mode, state in memory.
   subprocess.Popen(["tailscaled", "--tun=userspace-networking", "--state=mem:"])
   time.sleep(3)
   subprocess.run(["tailscale", "up", "--authkey=tskey-auth-...", "--hostname=colab-weightslab"], check=True)
   print(subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True).stdout)  # 100.x.y.z

The backend itself needs nothing special: ``wl.serve(serving_grpc=True)``
listens on ``0.0.0.0:50051``, which includes the Tailscale address. Leave
``serving_bore`` off.

On a **Linux server or VM** you control, install Tailscale normally
(``curl -fsSL https://tailscale.com/install.sh | sh`` then ``sudo tailscale up``):
no userspace mode, no auth key needed if you log in interactively.

On your machine
---------------

With Tailscale on and logged in to the same account:

.. code-block:: bash

   pip install weightslab
   weightslab start --backend-host 100.101.102.103   # the address printed by the remote machine

Then open http://localhost:8080. The studio connects to the remote backend
and the run streams live.

``weightslab start`` uses ``--backend-port 50051`` by default; pass
``--backend-port`` if the backend serves on another port. No
``weightslab tunnel`` is needed: the VPN already connects the two machines.

Troubleshooting
---------------

**The studio stays on the landing page ("No training run detected").**

- ``tailscale status`` on your machine must list the remote machine
  (``colab-weightslab``) as online. If it is missing, rerun the Tailscale cell
  and check the auth key is valid (not expired or revoked).
- Check the backend runs: the notebook's ``wl.serve(...)`` output shows
  ``[gRPC] Server started and listening on 0.0.0.0:50051``.
- Check the address and port: ``weightslab start`` prints
  ``proxying gRPC-Web -> <host>:<port>``.
- Test the connection from your machine: ``tailscale ping 100.101.102.103``.

**TLS errors, or it connects but every call fails.** The remote backend is
plaintext by default (``GRPC_TLS_ENABLED=0``), and a local ``weightslab start``
turns TLS on when it finds certificates in ``WEIGHTSLAB_CERTS_DIR``. Start it
with ``--no-certs`` (``weightslab start --no-certs --backend-host ...``), or
give both sides the same certificates (see :doc:`security`). Tailscale already
encrypts the traffic between the two machines.

**Several Colab runtimes.** Each joins as ``colab-weightslab``,
``colab-weightslab-1``… Use the address the notebook printed.

**A company network blocks Tailscale.** Tailscale falls back to its relays
(DERP) over HTTPS, so it usually still works, only slower. If not, use a
public raw-TCP tunnel instead: see :ref:`studio-tunnel`.

Other VPNs
----------

Any VPN that puts both machines on one network works the same way: start the
backend with ``wl.serve(serving_grpc=True)`` on the remote machine and run
``weightslab start --backend-host <remote VPN address>`` locally. ZeroTier
and a plain WireGuard setup are common alternatives. Colab cannot create a
network device, so there the VPN client must support a userspace mode, as
Tailscale does.
