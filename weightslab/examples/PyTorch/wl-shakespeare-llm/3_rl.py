"""Step 3 of 3 -- reinforcement learning (GRPO-style) on a programmatic reward.

Starts from step 2's model (``<export_dir>/sft.pt``). There are no answers to
copy any more: for each ``<say> SPEAKER`` prompt the model writes
``group_size`` lines, a reward function scores each one, and the policy is
pushed towards the lines that scored above their group's average:

- reward (``common.reward``, in [0, 1]): the share of words that are real
  words of the play, a length between 20 and 70 characters, and a proper
  ending (punctuation, then a newline);
- advantage: (reward - group mean) / group std -- GRPO's baseline, no value
  network;
- loss: - advantage x mean log-probability of the line, plus ``kl_coef`` x
  the KL to the frozen SFT model, so the policy does not drift into
  reward-hacking gibberish.

In Weights Studio each sample is one prompt: the grid shows its last best
line as the prediction, sortable by ``train_metric/reward`` (its group's mean
reward), ``reward_best`` and ``kl``; plots follow the reward and the KL step
by step. The model is exported to ``<export_dir>/rl.pt``.

Run:  python 3_rl.py   (after 2_sft.py; open the URL, press Train)
"""
import copy
import itertools
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
from torch.utils.data import Dataset

import weightslab as wl

import common


class Prompts(Dataset):
    """One ``<say> SPEAKER`` prompt per sample (each speaker several times,
    so a batch holds several speakers)."""

    def __init__(self, speakers, stoi, itos, repeats=8):
        self.prompts = [f"{common.SAY} {s}\n" for s in speakers] * repeats
        self.stoi, self.itos = stoi, itos

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, i):
        return torch.tensor(common.encode(self.prompts[i], self.stoi)), 0

    def get_items(self, i, include_metadata=False, include_labels=False, include_images=False):
        text = self.prompts[i] if include_images else None
        meta = {"speaker": self.prompts[i].split(" ", 1)[1].strip()} if include_metadata else {}
        return text, str(i), (0 if include_labels else None), meta


def collate(batch):
    """Items come as (prompt ids, sample id, label). Prompts differ in length:
    keep them as a list (generation handles it); ids as the default would."""
    ids = [item[1] for item in batch]
    try:
        ids = torch.as_tensor(ids)
    except (TypeError, ValueError):
        pass
    return [item[0] for item in batch], ids, torch.zeros(len(batch), dtype=torch.long)


class PolicyLoss(nn.Module):
    """GRPO loss per prompt: -advantage x mean log-prob of each line, averaged
    over the group, + kl_coef x the mean per-character KL to the SFT model."""

    def __init__(self, kl_coef):
        super().__init__()
        self.kl_coef = kl_coef

    def forward(self, logp, ref_logp, mask, advantages):
        # logp, ref_logp, mask: (B, G, T); advantages: (B, G)
        n = mask.sum(-1).clamp(min=1)
        mean_logp = (logp * mask).sum(-1) / n
        # k3 estimator of KL(policy || ref), always >= 0
        log_ratio = (ref_logp - logp) * mask
        kl = ((log_ratio.exp() - 1 - log_ratio) * mask).sum(-1) / n
        per_line = -advantages * mean_logp + self.kl_coef * kl
        return per_line.mean(dim=1)


def token_logprobs(module, seqs, starts, pad):
    """Log-prob of each generated token under *module*: (rows, T) and the
    mask of generated positions."""
    width = max(len(s) for s in seqs)
    x = common.pad_batch(seqs, pad, width).to(next(module.parameters()).device)
    logits = module(x[:, :-1]).float()
    logp = F.log_softmax(logits, dim=-1).gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1)
    mask = torch.zeros_like(logp)
    for r, (s, st) in enumerate(zip(seqs, starts)):
        mask[r, st - 1:len(s) - 1] = 1.0
    return logp, mask


if __name__ == "__main__":
    start_time = time.time()
    parameters = common.load_config("rl")
    wl.watch_or_edit(parameters, flag="hyperparameters", poll_interval=1.0)
    device = common.device_of(parameters)
    parameters["device"] = device
    log_dir = parameters["root_log_dir"]
    os.makedirs(log_dir, exist_ok=True)

    # ---- the SFT model (the policy) and a frozen copy (the KL reference) ----
    _model, stoi, itos, blob = common.import_model(os.path.join(parameters["export_dir"], "sft.pt"), device)
    _model.itos = itos
    block = int(_model.block_size)
    reference = copy.deepcopy(_model).eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    speakers = blob.get("speakers") or ["ROMEO", "JULIET"]

    text = common.load_text(parameters.get("data_root") or os.path.join(os.path.dirname(log_dir), "data"))
    words = common.word_set(text)
    _prompts = Prompts(speakers, stoi, itos)

    model = wl.watch_or_edit(_model, flag="model", device=device, compute_dependencies=True,
                             skip_previous_auto_load=parameters.get("skip_checkpoint_load", False))
    optimizer = wl.watch_or_edit(
        torch.optim.AdamW(model.parameters(), lr=float(parameters.get("optimizer", {}).get("lr", 5e-5))),
        flag="optimizer")
    train_cfg = parameters.get("data", {}).get("train_loader", {})
    train_loader = wl.watch_or_edit(
        _prompts, flag="data", loader_name="train_loader",
        batch_size=int(train_cfg.get("batch_size", 8)), shuffle=train_cfg.get("shuffle", True),
        is_training=True, compute_hash=False, preload_labels=False, preload_metadata=True,
        collate_fn=collate, enable_h5_persistence=parameters.get("ledger_enable_h5_persistence", True))
    group = int(parameters.get("group_size", 6))
    criterion = wl.watch_or_edit(PolicyLoss(float(parameters.get("kl_coef", 0.05))),
                                 flag="loss", signal_name="train-loss-grpo", log=True)

    wl.serve(serving_grpc=parameters.get("serving_grpc", True))
    if parameters.get("autostart"):
        wl.start_training()      # no need to press Train

    max_steps = int(parameters.get("max_steps", 0) or 0)
    sample_every = int(parameters.get("sample_every", 50))
    export_every = int(parameters.get("export_every", 250))
    max_new = int(parameters.get("max_new", 80))
    temperature = float(parameters.get("temperature", 1.0))
    export_path = os.path.join(parameters["export_dir"], "rl.pt")
    samples_path = os.path.join(log_dir, "lines.txt")
    newline = stoi["\n"]
    print("=" * 64)
    print(f" Step 3/3 RL (GRPO) | from step {blob.get('step')} of SFT")
    print(f" prompts: <say> SPEAKER for {', '.join(speakers)}; {group} lines per prompt")
    print(f" {max_steps or 'unlimited'} steps; export -> {export_path}")
    print(" Press Train in Weights Studio to start.")
    print("=" * 64 + "\n")

    def export(age):
        common.export_model(common.inner_module(model), stoi, itos, export_path, age,
                            extra={"speakers": speakers})

    tqdm_display = parameters.get("tqdm_display", True)
    steps = tqdm.tqdm(itertools.count(), desc="RL", ncols=120,
                      bar_format="{desc}: {n} steps [{elapsed}, {rate_fmt}] | {postfix}") \
        if tqdm_display else itertools.count()
    age = 0
    for _ in steps:
        prompt_ids, ids, _labels = next(train_loader)
        prompt_ids = [p.tolist() for p in prompt_ids]

        # 1. Sample a group of lines per prompt (no gradient, no tracking).
        policy = common.inner_module(model)
        flat_prompts = [p for p in prompt_ids for _ in range(group)]
        lines = common.generate(policy, flat_prompts, block, max_new, temperature, stop_id=newline)
        texts = [common.decode(l, itos) for l in lines]

        # 2. Score them; GRPO advantages within each group.
        scored = [common.reward(t, words) for t in texts]
        r = torch.tensor([s for s, _ in scored], device=device).view(-1, group)
        adv = (r - r.mean(dim=1, keepdim=True)) / (r.std(dim=1, keepdim=True) + 1e-4)

        # 3. One policy-gradient step on the whole batch.
        seqs = [(p + l)[-(block + 1):] for p, l in zip(flat_prompts, lines)]
        starts = [min(len(p), block) for p in flat_prompts]
        with wl.guard_training_context:
            optimizer.zero_grad()
            logp, mask = token_logprobs(model, seqs, starts, newline)
            with torch.no_grad():
                ref_logp, _ = token_logprobs(reference, seqs, starts, newline)
            B = len(prompt_ids)
            shape = (B, group, logp.shape[-1])
            per_prompt = criterion(logp.view(shape), ref_logp.view(shape), mask.view(shape), adv,
                                   batch_ids=ids)
            loss = per_prompt.mean()
            loss.backward()
            optimizer.step()

        # Per prompt: its group's rewards, and its best line as the prediction.
        with torch.no_grad():
            n = mask.view(shape).sum(-1).clamp(min=1)
            lr_ = (ref_logp - logp).view(shape) * mask.view(shape)
            kl = ((lr_.exp() - 1 - lr_) * mask.view(shape)).sum(-1) / n
        best = r.argmax(dim=1)
        best_ids = [lines[b * group + int(best[b])] for b in range(B)]
        width = max(len(x) for x in best_ids) or 1
        preds = torch.tensor([x + [-1] * (width - len(x)) for x in best_ids])
        wl.save_signals(batch_ids=ids, preds=preds, signals={
            "train_metric/reward": r.mean(dim=1),
            "train_metric/reward_best": r.max(dim=1).values,
            "train_metric/kl": kl.mean(dim=1),
        })
        parts = {k: sum(p[k] for _, p in scored) / len(scored) for k in ("words", "length", "ending")}
        wl.save_model_signals(signals={
            "rl/reward": float(r.mean()), "rl/kl": float(kl.mean()),
            "rl/reward_words": parts["words"], "rl/reward_length": parts["length"],
            "rl/reward_ending": parts["ending"],
        })

        age = model.get_age() if hasattr(model, "get_age") else age + 1
        if age > 0 and age % export_every == 0:
            export(age)
        if age > 0 and age % sample_every == 0:
            shown = [f"{common.decode(prompt_ids[b], itos).strip()}  =>  {texts[b * group + int(best[b])].strip()}"
                     f"   (reward {float(r[b].max()):.2f})" for b in range(min(B, 4))]
            with open(samples_path, "a", encoding="utf-8") as fh:
                fh.write(f"===== step {age} =====\n" + "\n".join(shown) + "\n\n")
            (steps.write if tqdm_display else print)(f"\n----- best lines at step {age} -----\n" + "\n".join(shown) + "\n")
        if tqdm_display:
            steps.set_postfix_str(f"reward={float(r.mean()):.3f} | kl={float(kl.mean()):.4f} | loss={float(loss):.3f}")
        if max_steps and age >= max_steps:
            break

    export(age)
    print(f"\nRL done at step {age} ({time.time() - start_time:.0f}s). Model exported to {export_path}.")
    wl.write_history()
    wl.write_dataframe()
    if parameters.get("keep_serving", True):
        wl.keep_serving()      # inspect the run in the Studio; Ctrl+C to quit
