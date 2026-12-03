# The three LLM training steps, on tiny Shakespeare

One small character-level GPT (NanoGPT from WeightsLab's model zoo) goes
through the three stages every chat LLM goes through, each one a WeightsLab
run you can watch, inspect and edit in Weights Studio:

| Step | Script | Learns | Data | Loss |
|---|---|---|---|---|
| 1. Pre-training | `1_pretrain.py` | the language: spelling, words, the layout of a play | 1 MB of Shakespeare, windows of 128 characters | next character, every position |
| 2. Supervised fine-tuning (SFT) | `2_sft.py` | to answer prompts | prompt / answer pairs built from the play | next character, **on the answer only** |
| 3. Reinforcement learning (RL) | `3_rl.py` | to write better lines than its examples | prompts only, no answers | GRPO policy gradient on a reward, + KL to the SFT model |

The two SFT tasks, written as plain text with two markers added to the
alphabet:

```
<who> Why, such is love's transgression.      ->  ROMEO
<say> JULIET                                  ->  a line in Juliet's voice
```

The RL reward (`common.reward`, in [0, 1]) scores a generated line on real
words of the play (60%), a length of 20-70 characters (20%) and a proper
ending (20%). For each prompt the model writes `group_size` lines; a line's
advantage is its reward against its group's (GRPO), and a KL term keeps the
policy close to the SFT model so it cannot drift into reward-hacking
gibberish.

## Run

```bash
python 1_pretrain.py     # press Train in the Studio; exports logs/export/pretrain.pt
python 2_sft.py          # starts from pretrain.pt; exports logs/export/sft.pt
python 3_rl.py           # starts from sft.pt; exports logs/export/rl.pt
```

Each step stops at its `max_steps` (`config.yaml`) and keeps serving the
Studio so you can look at the run; press Ctrl+C, then start the next step.
Stopped early, a step still exported its model every `export_every` steps.
To run the three in a row with no clicks, set `autostart: true` and
`keep_serving: false`.

On a laptop CPU: about 10 min for pre-training, 5 for SFT, 10 for RL with the
defaults. With a GPU, raise `max_steps` and the model size in `config.yaml`.

## What to look at in Weights Studio

- **Pre-training**: each sample is a window of text; sort by loss to find the
  passages it struggles with; the Modeling tab shows each attention head.
- **SFT**: each sample is a prompt + answer; sort by `test_metric/exact` to
  see which speakers or lines it gets wrong; the target and prediction show
  as text. `logs/sft/answers.txt` follows a few test prompts over training.
- **RL**: each sample is a prompt; its prediction is its best line so far,
  sortable by `train_metric/reward`, `reward_best` and `kl`. The plots
  `rl/reward`, `rl/kl` and the reward's parts (`rl/reward_words`,
  `rl/reward_length`, `rl/reward_ending`) show what the policy is learning,
  and whether the KL keeps it honest. `logs/rl/lines.txt` keeps the best
  lines over training.

An architecture edited in the Studio (neurons added or pruned) carries over
to the next step: the export holds the whole model.
