# Small models

One shared way to find, check and run small models on an ordinary processor. It is for plug-ins that want a trained model beside their rules. Nothing is ever downloaded. One model comes with the package, for [clause search](../search/README.md).

    pip install onnxruntime numpy "tokenizers<1"

These are needed only when a model is opened. `import lexnext.models` needs nothing. (`tokenizers` 1.0 dropped the character positions that this relies on.)

## Using a model

```python
from lexnext.models import ModelUnavailableError, find_model, open_model

model = open_model("/models/obligations")  # or find_model("obligations")

pieces = model.tokenize([text])  # each has ids, and the place of each token in the text
results = model.map(lambda piece: model.run("encoder", ids=[piece.ids]), pieces)
```

- `find_model(name)` looks for a folder of that name in the folder that `LEXNEXT_MODELS` gives.
- `tokenize` never cuts text off. A text over the model's limit gives several pieces.
- `map` runs one piece on each processor at once. That is faster than a batch, because nothing is padded, and it uses far less memory. It uses up to eight threads, or one in a batch worker. Change that with `threads=` or `LEXNEXT_MODEL_THREADS`.
- `model.manifest.fingerprint` changes whenever the model does. Keep it with stored results.
- A model can be shared by threads, and pickled for worker processes, which read the files again.

## When there is no model

| What happened | Error | What a plug-in should do |
| --- | --- | --- |
| No folder, or a package is missing | `ModelUnavailableError` | Use the rules alone if the user did not ask for the model. If they did, let the error through. |
| A file is damaged, changed or unsafe | `ModelFileError` | Let the error through. Never go on quietly. |

Give the version with the model another extractor id, as the obligations plug-in does (`obligations.rules` and `obligations.model`). Then every result says which one made it.

## What is checked before a file loads

- Each file has the size and SHA-256 that `model.json` gives, and the bytes that were checked are the bytes that load.
- Paths are plain file names in the model's own folder.
- Only ONNX files and `tokenizer.json` load. There is no pickle, and no code from a model folder runs.
- An ONNX file may not read weights from other files, and may use only operators built into onnxruntime.
- onnxruntime's usage reports are turned off.

The checksums show that a model is whole and is the one described. They do not show who made it, and a hostile model could still use a lot of memory or time. Use models from people you trust.

## Making a model folder

`tools/shrink.py` turns a trained ModernBERT-type encoder (safetensors, such as Ettin) into a small, fast ONNX file. `tools/pack.py` writes `model.json`. Both explain themselves with `--help`.

The first output of the file that `shrink.py` makes is always `hidden`, the encoder's last layer. The heads follow in the order you gave them, and `run` returns them in that order:

```python
hidden, verbs = model.run("encoder", ids=[piece.ids])
```

**Never use plain 8-bit rounding.** On processors without VNNI instructions, which includes many laptops, it overflows without an error and the answers are wrong. `shrink.py` rounds to 7 bits, which is the same size and safe everywhere, and leaves the most sensitive layers alone.

## Figures

The obligations model (Ettin 32M, not published) on 35 contracts it was not trained on, 560 labelled duties, rights and bans. AI made the labels, so this is agreement, not accuracy. These contracts were used to choose the settings. Times are for 50,000 characters on a 4-core Intel Xeon at 2.3 GHz, for the model alone. "Older chip" is the same machine with AVX-512, AMX and VNNI hidden, so a real older laptop will differ.

| | Found | Finds right | Time | Memory of the process |
| --- | --: | --: | --: | --: |
| Rules alone | 66.8% | 77.9% | | |
| Usual export, 8 bits | 78.9% | 77.8% | 3.6 s | 1,400 MB |
| Usual export, 8 bits, older chip | 67.0% | 79.2% | 4.6 s | 1,390 MB |
| This folder's tools, full precision | 78.6% | 78.0% | 1.4 s | 380 MB |
| This folder's tools, 7 bits | 79.3% | 77.6% | 0.8 s | 360 MB |
| The same, older chip | 78.9% | 77.6% | 1.5 s | 340 MB |
| The same, older chip, one thread | 78.9% | 77.6% | 3.5 s | 270 MB |

Differences of a point or less are a handful of finds and mean nothing. The model folder is 39.5 MB, and the three packages take about 140 MB on disk. Not measured: Macs, Windows, and processors from AMD or ARM.

A larger obligations model (Ettin 68M, not published) goes from 278 MB to 77 MB. The small file agrees with the full one on 99.2% of the verbs it guesses in the same 35 contracts, and on 99.3% on the older chip. It takes 1.2 to 1.7 s for 50,000 characters, or 2.6 s on the older chip, and the process uses about 470 MB.
