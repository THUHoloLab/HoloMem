# HoloMem

HoloMem builds a language model's context from passages it retrieves from memory. AIC-Mem evaluates what that context contributes to an answer and how much it costs to serve.

Both examples run offline from the repository root with Python 3.10+ and NumPy (`python -m pip install numpy`). They use invented notes and scores.

## HoloMem

[HoloMem](holomem.py) stores passages in source order. For each query, it ranks them by embedding similarity, asks a selector to choose anchors from short previews, then packs the anchors before their same-source neighbors up to the reader's token budget.

This example uses a two-topic encoder, counts each character as one token, and has the selector accept the first preview. The budget fits one note.

```python
import numpy as np
from holomem import HoloMem

class TopicEncoder:
    def encode(self, texts, normalize_embeddings=True):
        return np.array([[1, 0] if "key" in t.lower() else [0, 1] for t in texts])

class CharacterTokenizer:
    def encode(self, text, **kwargs):
        return list(text)

    def decode(self, tokens, **kwargs):
        return "".join(tokens)

notes = [
    {"session": "workshop", "text": "The paint is dry."},
    {"session": "workshop", "text": "The key is in the drawer."},
]
memory = HoloMem(notes, TopicEncoder(), CharacterTokenizer())
context = memory.context("Where is the key?", select=lambda prompt: '{"selected": [1]}', budget=27)
print(context)  # - The key is in the drawer.
```

With a model, supply its selector response through `select` and use the reader's tokenizer. Call `memory.messages(...)` to get the system and user messages for the reader.

## AIC-Mem

[AIC-Mem](aic_mem/) compares systems on the same questions with a shared reader. It measures accuracy, information gain (the change in gold-answer log probability relative to empty context), and serving cost. Under a fixed budget, its Shapley calculation divides the space covered jointly by several systems among them.

Each row below represents one hypothetical system. The share is reported in the same order as the input rows.

```python
from aic_mem.reproduction.coverage_geometry import coverage_batch

# Accuracy (fraction), gain (bits/question), cost (USD/question)
systems = [[0.80, 1.20, 0.004], [0.75, 1.05, 0.002]]
allocation, volume = coverage_batch([systems], budget=0.010)  # USD/question
print((100 * allocation[0] / volume[0]).round(1).tolist())  # [46.3, 53.7]
```

### Reproduce the QuALITY evaluation

For the archived comparison, install the [offline dependencies](aic_mem/requirements.txt) and place `freeze.json`, `quality_per_question.csv`, `quality_reference.csv`, and `paired_reference.csv` from the reproduction archive in `aic_mem/reproduction/`. Run `python aic_mem/reproduction/recompute_tables.py` to check the reference tables and print the results. The [additional analyses](aic_mem/revision_scripts/) cover budget sensitivity, open-ended answers, and comparisons across readers.
