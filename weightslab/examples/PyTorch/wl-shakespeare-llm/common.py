"""What the three steps share: the text, the alphabet, the SFT / RL data,
the reward, generation, and handing a model from one step to the next.

The three steps are the three stages of training an LLM, on a character-level
GPT small enough for a laptop:

1. ``1_pretrain.py`` -- predict the next character of tiny Shakespeare.
2. ``2_sft.py`` -- supervised fine-tuning on prompt / answer pairs, the loss
   on the answer only.
3. ``3_rl.py`` -- reinforcement learning: the model writes lines, a reward
   function scores them, GRPO-style policy gradient with a KL leash to the
   SFT model.

Each step ends by exporting its model to ``<export_dir>/<step>.pt``; the next
step starts from it. An export holds the whole module (an architecture edited
in the Studio -- neurons added or pruned -- carries over) and the alphabet.
"""
import os
import random
import re
import ssl
import urllib.request
from collections import Counter

import torch
import torch.nn.functional as F

# Windows SSL fix: some Windows cert stores contain malformed ASN1 certs that
# crash ssl.create_default_context(). Fall back to unverified only when broken.
try:
    ssl.create_default_context()
except ssl.SSLError:
    ssl._create_default_https_context = ssl._create_unverified_context

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
HERE = os.path.dirname(os.path.abspath(__file__))

# The prompt markers of the SFT / RL formats. Not in Shakespeare's text: they
# are added to the alphabet from step 1, so every step shares one vocabulary.
WHO = "<who>"      # "<who> a line\n"      -> "SPEAKER\n"   (who says this line?)
SAY = "<say>"      # "<say> SPEAKER\n"     -> "a line\n"    (write a line for SPEAKER)
EXTRA_CHARS = "<>"


# =============================================================================
# Config, text, alphabet
# =============================================================================
def load_config(step: str) -> dict:
    """The shared settings of config.yaml, overlaid with the step's section."""
    import yaml
    with open(os.path.join(HERE, "config.yaml"), "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    step_cfg = cfg.pop("steps", {}).get(step, {}) or {}
    out = {k: v for k, v in cfg.items()}
    for key, value in step_cfg.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = {**out[key], **value}
        else:
            out[key] = value
    base = out.get("root_log_dir") or "./logs"
    base = os.path.normpath(base if os.path.isabs(base) else os.path.join(HERE, base))
    out["root_log_dir"] = os.path.join(base, step)
    export = out.get("export_dir") or os.path.join(base, "export")
    out["export_dir"] = os.path.normpath(export if os.path.isabs(export) else os.path.join(HERE, export))
    out.setdefault("experiment_name", f"shakespeare_{step}")
    return out


def load_text(data_root: str) -> str:
    """tiny Shakespeare, downloaded once into *data_root*."""
    os.makedirs(data_root, exist_ok=True)
    path = os.path.join(data_root, "tinyshakespeare.txt")
    if not os.path.exists(path):
        print(f"Downloading tiny Shakespeare to {path}")
        urllib.request.urlretrieve(DATA_URL, path)
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def build_alphabet(text: str):
    chars = sorted(set(text) | set(EXTRA_CHARS))
    return {c: i for i, c in enumerate(chars)}, chars


def encode(s: str, stoi: dict) -> list:
    return [stoi[c] for c in s if c in stoi]


def decode(ids, itos) -> str:
    return "".join(itos[int(i)] for i in ids if 0 <= int(i) < len(itos))


def device_of(parameters: dict):
    dev = parameters.get("device", "auto")
    if dev == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(dev)


# =============================================================================
# Speeches: (speaker, first line) pairs of the play, for SFT and RL
# =============================================================================
def speeches(text: str, max_line: int):
    """Every speech's speaker and first line (``NAME:\\nline``)."""
    out = []
    for block in text.split("\n\n"):
        lines = block.strip("\n").split("\n")
        if len(lines) < 2 or not re.fullmatch(r"[A-Z][A-Za-z' ]*:", lines[0]):
            continue
        speaker, line = lines[0][:-1].upper(), lines[1].strip()
        if 8 <= len(line) <= max_line:
            out.append((speaker, line))
    return out


def top_speakers(pairs, k: int):
    return [s for s, _ in Counter(s for s, _ in pairs).most_common(k)]


def sft_examples(pairs, speakers, seed: int = 0):
    """Prompt / answer pairs of the two SFT tasks, for the speakers kept."""
    keep = set(speakers)
    rng = random.Random(seed)
    out = []
    for speaker, line in pairs:
        if speaker not in keep:
            continue
        out.append({"task": "who", "prompt": f"{WHO} {line}\n", "answer": f"{speaker}\n"})
        out.append({"task": "say", "prompt": f"{SAY} {speaker}\n", "answer": f"{line}\n"})
    rng.shuffle(out)
    return out


# =============================================================================
# The reward of step 3 (programmatic, so the RL is verifiable)
# =============================================================================
def word_set(text: str) -> set:
    return set(re.findall(r"[a-z']+", text.lower()))


def reward(line: str, words: set, min_len: int = 20, max_len: int = 70):
    """Score one generated line in [0, 1], and its parts.

    - ``words``: the share of its words (2+ letters) that are real words of
      the play -- no invented spellings -- scaled down below 4 words, so a
      line of one lucky word does not score;
    - ``length``: between *min_len* and *max_len* characters;
    - ``ending``: it ends the line (newline) on a punctuation mark.
    """
    body = line.split("\n")[0]
    tokens = [t for t in re.findall(r"[a-z']+", body.lower()) if len(t.strip("'")) >= 2]
    real = (sum(t in words for t in tokens) / len(tokens)) * min(1.0, len(tokens) / 4) if tokens else 0.0
    length = 1.0 if min_len <= len(body) <= max_len else 0.0
    last = body.rstrip()[-1:]
    ending = 1.0 if "\n" in line and last and last in ".,;:!?" else 0.0
    total = 0.6 * real + 0.2 * length + 0.2 * ending
    return total, {"words": real, "length": length, "ending": ending}


# =============================================================================
# Model hand-over between steps
# =============================================================================
def export_model(module, stoi, itos, path: str, step: int, extra: dict = None):
    """Save the whole module (edited architectures included) and the alphabet.

    With dill, as WeightsLab's own architecture files: a model wrapped with
    ``compute_dependencies=True`` holds layer operations plain pickle (and so
    ``torch.save``) cannot serialize."""
    import dill
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        dill.dump({"model": module, "stoi": stoi, "itos": itos, "step": int(step), **(extra or {})}, fh)
    os.replace(tmp, path)


def import_model(path: str, device):
    import dill
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run the previous step first (it exports its model there).")
    with open(path, "rb") as fh:
        blob = dill.load(fh)
    return blob["model"].to(device), blob["stoi"], blob["itos"], blob


def inner_module(model):
    """The user's nn.Module behind WeightsLab's wrapper (no tracking hooks)."""
    from weightslab.components.model_representation import resolve_inner
    return resolve_inner(model) or model


# =============================================================================
# Generation
# =============================================================================
@torch.no_grad()
def generate(module, prompts_ids, block: int, max_new: int, temperature: float = 0.8,
             stop_id: int = None):
    """Continue each prompt (list of id lists) by up to *max_new* tokens, all
    in one batch; a row stops at *stop_id*. Returns the new ids per row."""
    module_was_training = module.training
    module.eval()
    device = next(module.parameters()).device
    rows = [list(p) for p in prompts_ids]
    new = [[] for _ in rows]
    done = [False] * len(rows)
    for _ in range(max_new):
        ctx = [r[-block:] for r in rows]
        width = max(len(c) for c in ctx)
        # Left-pad so every row's last token sits at the same position, with
        # newlines (what precedes a speech in the play), not an unseen token.
        pad = stop_id if stop_id is not None else ctx[0][0]
        x = torch.tensor([[pad] * (width - len(c)) + c for c in ctx], device=device)
        logits = module(x)[:, -1, :] / max(temperature, 1e-5)
        nxt = torch.multinomial(F.softmax(logits.float(), dim=-1), 1).squeeze(1).tolist()
        for i, t in enumerate(nxt):
            if done[i]:
                continue
            rows[i].append(t)
            new[i].append(t)
            if stop_id is not None and t == stop_id:
                done[i] = True
        if all(done):
            break
    module.train(module_was_training)
    return new


def pad_batch(seqs, pad: int, length: int = None):
    length = length or max(len(s) for s in seqs)
    return torch.tensor([s[:length] + [pad] * (length - len(s[:length])) for s in seqs])
