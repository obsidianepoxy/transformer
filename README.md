# transformer — a GPT from scratch, in one notebook

A character-level transformer written out by hand: the attention head, multi-head attention,
feed-forward, the block, the model, the training loop, sampling, and a checkpoint you can load in
a fresh process. About a million parameters, trained on 1.1 MB of Shakespeare in a couple of
minutes on a CPU.

```
pip install -r requirements.txt
jupyter lab transformer.ipynb        # or: python3 tools/run_notebook.py
```

`SMOKE=1` runs 60 steps instead of 600 — that is what the tests use.

## What is in the notebook

1. **data** — character tokenizer, train/val split, `get_batch`
2. **one attention head** — `query @ key.T` scaled, a lower-triangular mask, softmax, weighted values
3. **multi-head** — several heads side by side, then a projection
4. **feed-forward** — the 4× widening with ReLU
5. **block** — pre-norm residual around attention and feed-forward
6. **GPT** — token + position embeddings, the blocks, a final layer norm, the logits
7. **two checks** — shapes, and causality: changing a later character must not move earlier logits
8. **training** — AdamW, cross-entropy, `estimate_loss` over several batches
9. **sampling** — temperature and top-k
10. **checkpoint + inference** — `model.pt` and the twenty lines that load it and generate

## Files

| file | what |
| ---- | ---- |
| `transformer.ipynb` | the notebook |
| `data/tiny_shakespeare.txt` | the corpus (1.1 MB, public domain) |
| `tools/make_notebook.py` | builds the notebook from the cell sources |
| `tools/run_notebook.py` | runs it top to bottom in a fresh kernel |
| `tests/test_notebook.py` | pytest: runs it in smoke mode and checks the loss fell and text came out |

## License

MIT
