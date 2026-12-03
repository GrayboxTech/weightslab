"""Step 2 of 3 -- supervised fine-tuning (SFT): answer prompts.

Starts from step 1's model (``<export_dir>/pretrain.pt``) and teaches it two
tasks written as prompt / answer text, built from the play itself:

- ``<who> a line``   -> the speaker of that line (one of ``top_speakers``);
- ``<say> SPEAKER``  -> a line in that speaker's voice.

This is how an LLM becomes an assistant: same next-token objective, but on
examples of the behaviour wanted, and the loss is counted on the ANSWER only
(the prompt is given, not learned).

In Weights Studio each sample is one prompt / answer pair: the grid shows its
text, its loss, and ``test_metric/exact`` (the whole answer right) -- sort by
it to see which speakers or lines the model gets wrong; "Why do these fail?"
works on any selection. The model is exported to ``<export_dir>/sft.pt`` for
step 3.

Run:  python 2_sft.py   (after 1_pretrain.py; open the URL, press Train)
"""
import itertools
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
from torch.utils.data import Dataset

import weightslab as wl

import common

IGNORE = -100


class PromptAnswers(Dataset):
    """Prompt / answer pairs as (input ids, target ids): the target is the
    next character on the answer, IGNORE on the prompt and the padding."""

    def __init__(self, examples, stoi, itos, block):
        self.examples, self.stoi, self.itos, self.block = examples, stoi, itos, block
        self.pad = stoi["\n"]

    def __len__(self):
        return len(self.examples)

    def _ids(self, i):
        ex = self.examples[i]
        p, a = common.encode(ex["prompt"], self.stoi), common.encode(ex["answer"], self.stoi)
        seq = (p + a)[: self.block + 1]
        x = seq[:-1]
        y = [IGNORE] * (len(p) - 1) + a
        y = y[: len(x)]
        x = x + [self.pad] * (self.block - len(x))     # right padding: causal, never read
        y = y + [IGNORE] * (self.block - len(y))
        return torch.tensor(x), torch.tensor(y), len(p)

    def __getitem__(self, i):
        x, y, _ = self._ids(i)
        return x, y

    def get_items(self, i, include_metadata=False, include_labels=False, include_images=False):
        ex = self.examples[i]
        text = (ex["prompt"] + ex["answer"]) if include_images else None
        meta = {"task": ex["task"]} if include_metadata else {}
        _, y, _ = self._ids(i)
        return text, str(i), (y.numpy() if include_labels else None), meta


class AnswerCE(nn.Module):
    """Cross-entropy per sample over its answer characters only."""

    def forward(self, logits, targets):
        per_token = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=IGNORE, reduction="none")
        mask = (targets != IGNORE).float()
        return (per_token * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


def train(loader, model, optimizer, criterion, device):
    with wl.guard_training_context:
        inputs, ids, targets = next(loader)
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits.float(), targets.long(), batch_ids=ids,
                         preds=logits.argmax(-1).masked_fill(targets == IGNORE, IGNORE)).mean()
        loss.backward()
        optimizer.step()
    return loss.detach().cpu().item()


def test(loader, model, criterion, device):
    """Mean answer loss, and the share of answers entirely right."""
    total, exact, n = 0.0, 0, 0
    for inputs, ids, targets in loader:
        with wl.guard_testing_context:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs)
            preds = logits.argmax(-1).masked_fill(targets == IGNORE, IGNORE)
            loss = criterion(logits.float(), targets.long(), batch_ids=ids, preds=preds)
            answer = targets != IGNORE
            right = ((preds == targets) | ~answer).all(dim=1).float()
            char_acc = ((preds == targets) & answer).sum(dim=1) / answer.sum(dim=1).clamp(min=1)
            wl.save_signals(batch_ids=ids, signals={"test_metric/exact": right,
                                                    "test_metric/answer_char_accuracy": char_acc},
                            preds_raw=logits, targets=targets, preds=preds)
            total += float(loss.sum())
            exact += int(right.sum())
            n += int(loss.numel())
    return total / max(n, 1), 100.0 * exact / max(n, 1)


def answer(module, prompt, stoi, itos, block, max_new=80):
    out = common.generate(module, [common.encode(prompt, stoi)], block, max_new,
                          temperature=0.5, stop_id=stoi["\n"])[0]
    return common.decode(out, itos)


if __name__ == "__main__":
    start_time = time.time()
    parameters = common.load_config("sft")
    wl.watch_or_edit(parameters, flag="hyperparameters", poll_interval=1.0)
    device = common.device_of(parameters)
    parameters["device"] = device
    log_dir = parameters["root_log_dir"]
    os.makedirs(log_dir, exist_ok=True)

    # ---- the pre-trained model and its alphabet ----
    _model, stoi, itos, blob = common.import_model(os.path.join(parameters["export_dir"], "pretrain.pt"), device)
    block = int(_model.block_size)
    _model.itos = itos

    # ---- data: prompt / answer pairs from the play ----
    data_cfg = parameters.get("data", {})
    text = common.load_text(parameters.get("data_root") or os.path.join(os.path.dirname(log_dir), "data"))
    pairs = common.speeches(text, int(parameters.get("max_line", 70)))
    speakers = common.top_speakers(pairs, int(parameters.get("top_speakers", 12)))
    examples = common.sft_examples(pairs, speakers)
    cut = int(len(examples) * (1 - float(data_cfg.get("test_share", 0.1))))
    _train, _test = PromptAnswers(examples[:cut], stoi, itos, block), PromptAnswers(examples[cut:], stoi, itos, block)

    model = wl.watch_or_edit(_model, flag="model", device=device, compute_dependencies=True,
                             skip_previous_auto_load=parameters.get("skip_checkpoint_load", False))
    optimizer = wl.watch_or_edit(
        torch.optim.AdamW(model.parameters(), lr=float(parameters.get("optimizer", {}).get("lr", 3e-4))),
        flag="optimizer")
    enable_h5 = parameters.get("ledger_enable_h5_persistence", True)
    train_cfg, test_cfg = data_cfg.get("train_loader", {}), data_cfg.get("test_loader", {})
    train_loader = wl.watch_or_edit(
        _train, flag="data", loader_name="train_loader",
        batch_size=int(train_cfg.get("batch_size", 32)), shuffle=train_cfg.get("shuffle", True),
        is_training=True, compute_hash=False, preload_labels=False, preload_metadata=True,
        enable_h5_persistence=enable_h5)
    test_loader = wl.watch_or_edit(
        _test, flag="data", loader_name="test_loader",
        batch_size=int(test_cfg.get("batch_size", 128)), shuffle=False,
        is_training=False, compute_hash=False, preload_labels=False, preload_metadata=True,
        enable_h5_persistence=enable_h5)
    train_criterion = wl.watch_or_edit(AnswerCE(), flag="loss", signal_name="train-loss-answer", log=True)
    test_criterion = wl.watch_or_edit(AnswerCE(), flag="loss", signal_name="test-loss-answer", log=True)

    wl.serve(serving_grpc=parameters.get("serving_grpc", True))
    if parameters.get("autostart"):
        wl.start_training()      # no need to press Train

    max_steps = int(parameters.get("max_steps", 0) or 0)
    eval_every = int(parameters.get("eval_full_to_train_steps_ratio", 250))
    sample_every = int(parameters.get("sample_every", 250))
    export_every = int(parameters.get("export_every", 250))
    export_path = os.path.join(parameters["export_dir"], "sft.pt")
    samples_path = os.path.join(log_dir, "answers.txt")
    probe = random.Random(1).sample(_test.examples, min(4, len(_test.examples)))
    print("=" * 64)
    print(f" Step 2/3 SFT | from step {blob.get('step')} of pre-training")
    print(f" {len(examples):,} prompt / answer pairs ({len(_train):,} train, {len(_test):,} test),"
          f" speakers: {', '.join(speakers)}")
    print(f" {max_steps or 'unlimited'} steps; export -> {export_path}")
    print(" Press Train in Weights Studio to start.")
    print("=" * 64 + "\n")

    def export(age):
        common.export_model(common.inner_module(model), stoi, itos, export_path, age,
                            extra={"speakers": speakers})

    tqdm_display = parameters.get("tqdm_display", True)
    steps = tqdm.tqdm(itertools.count(), desc="SFT", ncols=120,
                      bar_format="{desc}: {n} steps [{elapsed}, {rate_fmt}] | {postfix}") \
        if tqdm_display else itertools.count()
    test_loss = test_exact = None
    age = 0
    for _ in steps:
        train_loss = train(train_loader, model, optimizer, train_criterion, device)
        age = model.get_age() if hasattr(model, "get_age") else age + 1
        if age > 0 and age % eval_every == 0:
            test_loss, test_exact = test(test_loader, model, test_criterion, device)
        if age > 0 and age % export_every == 0:
            export(age)
        if age > 0 and age % sample_every == 0:
            lines = [f"{ex['prompt'].strip()}  =>  {answer(common.inner_module(model), ex['prompt'], stoi, itos, block).strip()}"
                     f"   (expected: {ex['answer'].strip()})" for ex in probe]
            with open(samples_path, "a", encoding="utf-8") as fh:
                fh.write(f"===== step {age} =====\n" + "\n".join(lines) + "\n\n")
            (steps.write if tqdm_display else print)(f"\n----- answers at step {age} -----\n" + "\n".join(lines) + "\n")
        if tqdm_display:
            post = f"train_loss={train_loss:.3f}"
            if test_loss is not None:
                post += f" | test_loss={test_loss:.3f} | exact={test_exact:.1f}%"
            steps.set_postfix_str(post)
        if max_steps and age >= max_steps:
            break

    export(age)
    print(f"\nSFT done at step {age} ({time.time() - start_time:.0f}s).")
    print(f"Model exported to {export_path}. Next: python 3_rl.py")
    wl.write_history()
    wl.write_dataframe()
    if parameters.get("keep_serving", True):
        wl.keep_serving()      # inspect the run in the Studio; Ctrl+C to quit
