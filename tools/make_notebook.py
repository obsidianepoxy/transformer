#!/usr/bin/env python3
"""Builds transformer.ipynb. Run it after editing a cell:

    python3 tools/make_notebook.py
"""

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells.append(md("""# A transformer from scratch

A small GPT — character level, about a million parameters — written out by hand: attention,
the block, the training loop, sampling. Nothing from `torch.nn` is used for the model itself
except `Linear`, `Embedding`, `LayerNorm`, `Dropout`.

**Read it in this order:** data → the attention head → multi-head → feed-forward → block → GPT →
training → sampling → the checkpoint.

**Run it:** top to bottom, no edits. About two minutes on a laptop CPU.

- `SMOKE=1` in the environment makes it 60 steps instead of 800 — that is what the tests use.
- It needs `data/tiny_shakespeare.txt` (1.1 MB, public domain) and `torch` (CPU is enough).
"""))

cells.append(code("""import os, math, time, torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)

SMOKE = os.environ.get("SMOKE") == "1"   # tiny run, used by the tests

block_size = 64        # how many characters the model sees at once
n_embd     = 128       # embedding width
n_head     = 4
n_layer    = 4
dropout    = 0.1
batch_size = 32
max_iters  = 60 if SMOKE else 600
eval_iters = 20 if SMOKE else 50
eval_every = 20 if SMOKE else 100
lr         = 3e-3

device = "cpu"
print("smoke:", SMOKE, "| steps:", max_iters, "| device:", device)"""))

cells.append(md("""## 1 · The data

A character level tokenizer is the smallest tokenizer there is: every character in the corpus is
one token. `encode` turns text into a list of ids, `decode` turns ids back into text."""))

cells.append(code("""text = open("data/tiny_shakespeare.txt", encoding="utf-8").read()
chars = sorted(set(text))
vocab_size = len(chars)

stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}

encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

data = torch.tensor(encode(text), dtype=torch.long)
cut = int(0.9 * len(data))
train_data, val_data = data[:cut], data[cut:]

print(f"{len(text):,} characters")
print(f"vocab: {vocab_size}  ->  {''.join(chars)!r}")
print(f"train {len(train_data):,}  val {len(val_data):,}")"""))

cells.append(code("""def get_batch(split, batch_size=batch_size, block_size=block_size):
    \"\"\"One batch of (input, target) pairs. y is x shifted one character to the left.\"\"\"
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

xb, yb = get_batch("train")
print("x", tuple(xb.shape), "y", tuple(yb.shape))
print("first pair:", repr(decode(xb[0].tolist()[:20])), "->", repr(decode(yb[0].tolist()[:20])))"""))

cells.append(md("""## 2 · One attention head

Every position asks a question (`query`), every earlier position offers an answer (`key`), and the
weighted sum of the values is the output. The lower-triangular mask is the whole trick: position
*t* may only look at positions ≤ *t*."""))

cells.append(code("""class Head(nn.Module):
    \"\"\"one head of causal self-attention\"\"\"

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)                       # (B, T, head_size)
        q = self.query(x)                     # (B, T, head_size)
        v = self.value(x)                     # (B, T, head_size)

        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5   # (B, T, T) scores
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # no peeking ahead
        wei = F.softmax(wei, dim=-1)          # rows sum to 1
        wei = self.dropout(wei)
        return wei @ v                        # (B, T, head_size)


class MultiHeadAttention(nn.Module):
    \"\"\"n_head heads in parallel, then one projection to mix them\"\"\"

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)]
        )
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))"""))

cells.append(md("""## 3 · Feed-forward, block, and the model

A block is attention + feed-forward, each wrapped in a residual connection with layer norm
**before** the sub-layer (pre-norm). The model stacks blocks over token + position embeddings and
ends in a linear layer that turns `n_embd` numbers into a score for every character."""))

cells.append(code("""class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.sa = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))     # talk to the past
        x = x + self.ffwd(self.ln2(x))   # think about it
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)     # (B, T, n_embd)
        x = self.drop(x)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)                          # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]      # crop to the context window
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature   # only the last position matters
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx


model = GPT(vocab_size, n_embd, n_head, n_layer, block_size, dropout).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"{n_params:,} parameters")"""))

cells.append(md("""## 4 · Two checks before training

Shapes, and **causality**: change a later character and the logits of every earlier position must
not move. If they do, the mask is wrong."""))

cells.append(code("""xb, yb = get_batch("train")
logits, loss = model(xb, yb)
assert logits.shape == (batch_size, block_size, vocab_size), logits.shape
print("logits", tuple(logits.shape), " loss", round(loss.item(), 3))

model.eval()
x1 = xb[:1]
x2 = x1.clone()
x2[0, -1] = (x2[0, -1] + 1) % vocab_size      # change the last character only
l1, _ = model(x1)
l2, _ = model(x2)
assert torch.allclose(l1[:, :-1], l2[:, :-1], atol=1e-5), "the model can see the future"
print("causality ok: changing the last token left the earlier logits unchanged")
model.train()"""))

cells.append(md("""## 5 · Training

AdamW on cross-entropy. Every `eval_every` steps the loss is measured on train and val batches —
a fair estimate over several batches, not the single noisy batch that was just used."""))

cells.append(code("""optimizer = torch.optim.AdamW(model.parameters(), lr=lr)


@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            x, y = get_batch(split)
            _, l = model(x, y)
            losses[i] = l.item()
        out[split] = losses.mean().item()
    model.train()
    return out


t0 = time.time()
history = []

for step in range(max_iters + 1):
    if step % eval_every == 0:
        m = estimate_loss()
        history.append((step, m["train"], m["val"]))
        print(f"step {step:4d}   train {m['train']:.3f}   val {m['val']:.3f}")
    if step == max_iters:
        break
    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print(f"\\n{max_iters} steps in {time.time() - t0:.1f}s")
print(f"train {history[0][1]:.3f} -> {history[-1][1]:.3f}")
print(f"val   {history[0][2]:.3f} -> {history[-1][2]:.3f}")
assert history[-1][1] < history[0][1], "the loss did not go down"
"""))

cells.append(md("""## 6 · Sampling

Start from a newline and let the model write. `temperature` flattens or sharpens the distribution;
`top_k` keeps only the k most likely characters."""))

cells.append(code("""model.eval()
start = torch.tensor([[stoi["\\n"]]], device=device)
out = model.generate(start, max_new_tokens=300, temperature=0.8, top_k=20)
print(decode(out[0].tolist()))"""))

cells.append(md("""## 7 · The checkpoint — and how to use it

`model.pt` holds the weights, the config and the vocabulary. The cell below is the whole inference
program: load the file, rebuild the model, generate. It does not depend on anything above it."""))

cells.append(code("""config = dict(vocab_size=vocab_size, n_embd=n_embd, n_head=n_head,
              n_layer=n_layer, block_size=block_size)
torch.save({"model": model.state_dict(), "config": config, "stoi": stoi, "itos": itos}, "model.pt")
print("saved model.pt", round(os.path.getsize("model.pt") / 1e6, 2), "MB")"""))

cells.append(code("""# ---- inference: this is all you need in a new script ----
ckpt = torch.load("model.pt", map_location="cpu", weights_only=False)
cfg, itos2 = ckpt["config"], ckpt["itos"]

m = GPT(cfg["vocab_size"], cfg["n_embd"], cfg["n_head"], cfg["n_layer"], cfg["block_size"], 0.0)
m.load_state_dict(ckpt["model"])
m.eval()

prompt = "\\nROMEO:"
ids = torch.tensor([[ckpt["stoi"][c] for c in prompt]])
out = m.generate(ids, max_new_tokens=120, temperature=0.8, top_k=20)
print("".join(itos2[i] for i in out[0].tolist()))"""))

cells.append(md("""## What next

- **bigger**: `n_layer=6, n_embd=192` — slower, better.
- **better tokenizer**: byte-pair encoding instead of characters (the shape of the model does not change).
- **longer context**: `block_size=128` — attention cost grows with its square.
- **faster**: run on a GPU with `device = "cuda"` and a larger `batch_size`.
"""))

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
with open("transformer.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("wrote transformer.ipynb with", len(cells), "cells")
