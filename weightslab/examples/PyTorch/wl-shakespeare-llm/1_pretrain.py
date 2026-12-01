"""Step 1 of 3 -- pre-training: predict the next character of tiny Shakespeare.

A GPT from the baseline zoo (NanoGPT by default) reads windows of
``block_size`` characters; the target is the same window shifted by one. This
is how every LLM starts: no labels, the text is its own target.

In Weights Studio: the grid shows every window as its text, sortable by its
loss; the Modeling tab shows the blocks and each head's attention. Every
``export_every`` steps (and at the end) the model is exported to
``<export_dir>/pretrain.pt`` for step 2.

Run:  python 1_pretrain.py   (then open the URL it prints, and press Train)
"""
import itertools
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
from torch.utils.data import Dataset

import weightslab as wl
from weightslab.examples.utils.baseline_models.pytorch import models as zoo

import common


class CharWindows(Dataset):
    """Windows of ``block`` characters, one every ``stride``: (input ids,
    the next character's id at each position)."""

    def __init__(self, text, stoi, itos, block, stride, offset=0):
        self.ids = torch.tensor(common.encode(text, stoi), dtype=torch.long)
        self.itos = itos
        self.block = block
        self.offset = offset
        self.starts = list(range(0, len(self.ids) - block - 1, max(1, stride)))

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        p = self.starts[i]
        return self.ids[p:p + self.block], self.ids[p + 1:p + self.block + 1]

    def get_items(self, i, include_metadata=False, include_labels=False, include_images=False):
        x, y = self[i]
        text = common.decode(x, self.itos) if include_images else None
        meta = {"char_offset": self.offset + self.starts[i]} if include_metadata else {}
        return text, str(i), (y.numpy() if include_labels else None), meta


class SequenceCE(nn.Module):
    """Cross-entropy per sample: the mean over its positions."""

    def forward(self, logits, targets):
        return F.cross_entropy(logits.transpose(1, 2), targets, reduction="none").mean(dim=1)


def train(loader, model, optimizer, criterion, device):
    with wl.guard_training_context:
        inputs, ids, targets = next(loader)
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits.float(), targets.long(), batch_ids=ids, preds=logits.argmax(-1)).mean()
        loss.backward()
        optimizer.step()
    return loss.detach().cpu().item()


def test(loader, model, criterion, device):
    total, right, count, n = 0.0, 0, 0, 0
    for inputs, ids, targets in loader:
        with wl.guard_testing_context:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs)
            preds = logits.argmax(-1)
            loss = criterion(logits.float(), targets.long(), batch_ids=ids, preds=preds)
            acc = (preds == targets).float().mean(dim=1)
            wl.save_signals(batch_ids=ids, signals={"test_metric/char_accuracy": acc},
                            preds_raw=logits, targets=targets, preds=preds)
            total += float(loss.sum())
            right += int((preds == targets).sum())
            count += int(targets.numel())
            n += int(loss.numel())
    return total / max(n, 1), 100.0 * right / max(count, 1)


if __name__ == "__main__":
    start_time = time.time()
    parameters = common.load_config("pretrain")
    wl.watch_or_edit(parameters, flag="hyperparameters", poll_interval=1.0)
    device = common.device_of(parameters)
    parameters["device"] = device
    log_dir = parameters["root_log_dir"]
    os.makedirs(log_dir, exist_ok=True)

    # ---- data: the alphabet is the play's characters + the SFT markers ----
    data_cfg = parameters.get("data", {})
    text = common.load_text(parameters.get("data_root") or os.path.join(os.path.dirname(log_dir), "data"))
    stoi, itos = common.build_alphabet(text)
    model_cfg = parameters.get("model", {})
    block = int(model_cfg.get("block_size", 128))
    cut = int(len(text) * float(data_cfg.get("train_share", 0.9)))
    train_cfg, test_cfg = data_cfg.get("train_loader", {}), data_cfg.get("test_loader", {})
    _train = CharWindows(text[:cut], stoi, itos, block, stride=int(train_cfg.get("stride", block // 2)))
    _test = CharWindows(text[cut:], stoi, itos, block, stride=int(test_cfg.get("stride", block)), offset=cut)

    # ---- model ----
    cls = getattr(zoo, model_cfg.get("class", "NanoGPT"))
    kwargs = {k: int(model_cfg[k]) for k in ("n_embd", "n_head", "n_layer") if k in model_cfg}
    if cls is zoo.NanoGPT and "dropout" in model_cfg:
        kwargs["dropout"] = float(model_cfg["dropout"])
    _model = cls(vocab_size=len(itos), block_size=block, **kwargs)
    _model.itos = itos                  # the Studio shows tokens as characters
    model = wl.watch_or_edit(_model, flag="model", device=device, compute_dependencies=True,
                             skip_previous_auto_load=parameters.get("skip_checkpoint_load", False))
    optimizer = wl.watch_or_edit(
        torch.optim.AdamW(model.parameters(), lr=float(parameters.get("optimizer", {}).get("lr", 1e-3))),
        flag="optimizer")
    enable_h5 = parameters.get("ledger_enable_h5_persistence", True)
    train_loader = wl.watch_or_edit(
        _train, flag="data", loader_name="train_loader",
        batch_size=int(train_cfg.get("batch_size", 64)), shuffle=train_cfg.get("shuffle", True),
        is_training=True, compute_hash=False, preload_labels=False, preload_metadata=False,
        enable_h5_persistence=enable_h5)
    test_loader = wl.watch_or_edit(
        _test, flag="data", loader_name="test_loader",
        batch_size=int(test_cfg.get("batch_size", 128)), shuffle=False,
        is_training=False, compute_hash=False, preload_labels=False, preload_metadata=False,
        enable_h5_persistence=enable_h5)
    train_criterion = wl.watch_or_edit(SequenceCE(), flag="loss", signal_name="train-loss-CE", log=True)
    test_criterion = wl.watch_or_edit(SequenceCE(), flag="loss", signal_name="test-loss-CE", log=True)

    wl.serve(serving_grpc=parameters.get("serving_grpc", True))
    if parameters.get("autostart"):
        wl.start_training()      # no need to press Train

    max_steps = int(parameters.get("max_steps", 0) or 0)
    eval_every = int(parameters.get("eval_full_to_train_steps_ratio", 500))
    sample_every = int(parameters.get("sample_every", 500))
    export_every = int(parameters.get("export_every", 250))
    export_path = os.path.join(parameters["export_dir"], "pretrain.pt")
    samples_path = os.path.join(log_dir, "samples.txt")
    newline = stoi["\n"]
    print("=" * 64)
    print(f" Step 1/3 pre-training | {len(text):,} characters, alphabet of {len(itos)}")
    print(f" {type(_model).__name__}: {sum(p.numel() for p in _model.parameters()) / 1e6:.2f}M parameters,"
          f" block {block}, on {device}")
    print(f" windows: train={len(_train):,}, test={len(_test):,}; "
          f"{max_steps or 'unlimited'} steps; export -> {export_path}")
    print(" Press Train in Weights Studio to start.")
    print("=" * 64 + "\n")

    def export(age):
        common.export_model(common.inner_module(model), stoi, itos, export_path, age)

    tqdm_display = parameters.get("tqdm_display", True)
    steps = tqdm.tqdm(itertools.count(), desc="Pre-training", ncols=120,
                      bar_format="{desc}: {n} steps [{elapsed}, {rate_fmt}] | {postfix}") \
        if tqdm_display else itertools.count()
    test_loss = test_acc = None
    age = 0
    for _ in steps:
        train_loss = train(train_loader, model, optimizer, train_criterion, device)
        age = model.get_age() if hasattr(model, "get_age") else age + 1
        if age > 0 and age % eval_every == 0:
            test_loss, test_acc = test(test_loader, model, test_criterion, device)
        if age > 0 and age % export_every == 0:
            export(age)
        if age > 0 and age % sample_every == 0:
            out = common.generate(common.inner_module(model), [[newline]], block, 300, stop_id=None)[0]
            text_out = common.decode(out, itos)
            with open(samples_path, "a", encoding="utf-8") as fh:
                fh.write(f"===== step {age} =====\n{text_out}\n\n")
            (steps.write if tqdm_display else print)(f"\n----- sample at step {age} -----\n{text_out}\n")
        if tqdm_display:
            post = f"train_loss={train_loss:.3f}"
            if test_loss is not None:
                post += f" | test_loss={test_loss:.3f} | test_char_acc={test_acc:.1f}%"
            steps.set_postfix_str(post)
        if max_steps and age >= max_steps:
            break

    export(age)
    print(f"\nPre-training done at step {age} ({time.time() - start_time:.0f}s).")
    print(f"Model exported to {export_path}. Next: python 2_sft.py")
    wl.write_history()
    wl.write_dataframe()
    if parameters.get("keep_serving", True):
        wl.keep_serving()      # inspect the run in the Studio; Ctrl+C to quit
