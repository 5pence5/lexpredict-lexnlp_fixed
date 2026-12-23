# SPDX-License-Identifier: MIT
"""Turn a trained ModernBERT-type encoder, such as Ettin, into a small and fast ONNX file.

    python -m lexnext.models.tools.shrink MODEL.safetensors CONFIG.json OUT.onnx \
        --head verbs=anchor.0:gelu,anchor.2:softmax --prefix enc. \
        --tokenizer tokenizer.json --sample contract.txt

Three things make it faster than an automatic export:

- One text at a time, so there is no padding and nothing to mask.
- Layers that look only at near words work in blocks, not on every pair.
- Weights become whole numbers of 7 bits. Eight bits overflow on processors
  without VNNI instructions, silently, and the answers there are then wrong.

The feed-forward outputs of a few layers lose more than all others together
when rounded. With a sample text, this finds them and leaves them as they are.

Needs ``numpy``, ``onnx``, ``onnxruntime``, ``safetensors`` and ``tokenizers``.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import Any

MICROSOFT = "com.microsoft"
BLOCK = 64

type Head = tuple[str, list[tuple[str, str]]]
"""The name of an output, and its linear layers, each with what follows it."""


class _Graph:
    """Collects nodes and constants."""

    def __init__(self) -> None:
        self.np: Any = import_module("numpy")
        self.onnx: Any = import_module("onnx")
        self.nodes: list[Any] = []
        self.constants: dict[str, Any] = {}

    def constant(self, name: str, value: Any, kind: str = "int64") -> str:
        """Add a constant once and return its name."""
        if name not in self.constants:
            array = self.np.array(value, dtype=kind, order="C")
            self.constants[name] = self.onnx.numpy_helper.from_array(array, name)
        return name

    def add(self, op: str, inputs: Sequence[str], *, name: str = "", **attributes: Any) -> str:
        """Add a node with one output and return the output's name."""
        output = name or f"{op}_{len(self.nodes)}"
        node = self.onnx.helper.make_node(op, list(inputs), [output], name=output, **attributes)
        self.nodes.append(node)
        return output


class _Encoder:
    """Writes the encoder and its heads, following the ModernBERT design."""

    def __init__(self, weights: Any, config: dict[str, Any], prefix: str, add: str = "") -> None:
        self.g = _Graph()
        self.weights, self.prefix, self.extra = weights, prefix, add
        self.width: int = config["hidden_size"]
        self.heads: int = config["num_attention_heads"]
        self.layers: int = config["num_hidden_layers"]
        self.every: int = config["global_attn_every_n_layers"]
        self.band: int = config["local_attention"] // 2
        self.eps: float = config.get("norm_eps", 1e-5)
        self.thetas = {
            True: float(config["global_rope_theta"]),
            False: float(config["local_rope_theta"] or config["global_rope_theta"]),
        }
        biased = [k for k in ("attention_bias", "mlp_bias", "norm_bias") if config.get(k)]
        if config.get("model_type") != "modernbert" or biased:
            raise ValueError("Only ModernBERT-type encoders without bias terms are supported")

    def build(self, heads: Sequence[Head], max_tokens: int) -> Any:
        """Return the model, with the outputs ``hidden`` and one for each head."""
        g, onnx = self.g, self.g.onnx
        self._positions(max_tokens)
        x = g.add("Gather", [self._weight("embeddings.tok_embeddings"), "ids"])
        x = self._norm(x, "embeddings.norm")
        for layer in range(self.layers):
            x = self._layer(x, layer)
        x = self._norm(x, "final_norm", name="" if self.extra else "hidden")
        if self.extra:
            table, _, row = self.extra.partition(":")
            fixed = g.constant("extra", self._tensor(table)[int(row or 0)], "float32")
            x = g.add("Add", [x, fixed], name="hidden")
        kind = onnx.TensorProto
        info = onnx.helper.make_tensor_value_info
        outputs = [info("hidden", kind.FLOAT, [1, "tokens", self.width])]
        for output, linears in heads:
            size = self._head(x, output, linears)
            outputs.append(info(output, kind.FLOAT, [1, "tokens", size]))
        graph = onnx.helper.make_graph(
            g.nodes,
            "encoder",
            [info("ids", kind.INT64, [1, "tokens"])],
            outputs,
            list(g.constants.values()),
        )
        versions = [onnx.helper.make_opsetid("", 18), onnx.helper.make_opsetid(MICROSOFT, 1)]
        return onnx.helper.make_model(graph, opset_imports=versions, ir_version=10)

    def _tensor(self, name: str) -> Any:
        return self.weights[name].astype("float32")

    def _weight(self, name: str) -> str:
        return self.g.constant(name, self._tensor(f"{self.prefix}{name}.weight"), "float32")

    def _norm(self, x: str, layer: str, name: str = "") -> str:
        return self.g.add(
            "LayerNormalization", [x, self._weight(layer)], name=name, axis=-1, epsilon=self.eps
        )

    def _times(self, x: str, name: str, matrix: Any) -> str:
        weight = self.g.constant(name, matrix.T, "float32")
        return self.g.add("MatMul", [x, weight], name=f"{name}/out")

    def _positions(self, most: int) -> None:
        """Work out how far apart tokens are, and how local layers are cut into blocks."""
        g, np = self.g, self.g.np
        size = self.width // self.heads
        for wide, theta in self.thetas.items():
            angles = np.outer(np.arange(most), 1 / theta ** (np.arange(0, size, 2) / size))
            g.constant(f"cos{wide}", np.cos(angles), "float32")
            g.constant(f"sin{wide}", np.sin(angles), "float32")
        first = g.constant("first", [0])
        second = g.constant("second", [1])
        zero, one, block = g.constant("0", 0), g.constant("1", 1), g.constant("block", BLOCK)
        self.length = g.add("Squeeze", [g.add("Shape", ["ids"], start=1, end=2)])
        self.end = g.add("Unsqueeze", [self.length, first])
        self.places = g.add("Unsqueeze", [g.add("Range", [zero, self.length, one]), first])
        rounded = g.add("Add", [self.length, g.constant("round", BLOCK - 1)])
        blocks = g.add("Div", [rounded, block])
        missing = g.add("Sub", [g.add("Mul", [blocks, block]), self.length])
        spare = g.add("Unsqueeze", [missing, first])
        more = g.add("Add", [spare, g.constant("band", self.band)])
        none, ends = g.constant("none", [0, 0, 0, 0]), g.constant("last", [0])
        before = g.constant("before", [0, self.band, 0, 0])
        self.pad_queries = g.add("Concat", [none, spare, ends], axis=0)
        self.pad_keys = g.add("Concat", [before, more, ends], axis=0)
        starts = g.add("Mul", [g.add("Range", [zero, blocks, one]), block])
        reach = np.arange(BLOCK + 2 * self.band)
        grid = [g.add("Unsqueeze", [starts, second]), g.constant("reach", reach[None])]
        self.grid = g.add("Add", grid)
        low = g.add("GreaterOrEqual", [self.grid, "band"])
        high = g.add("Less", [self.grid, g.add("Add", [self.length, "band"])])
        self.real = g.add("Cast", [g.add("And", [low, high])], to=g.onnx.TensorProto.INT32)
        far = np.abs(np.arange(BLOCK)[:, None] + self.band - reach[None]) > self.band
        g.constant("near", np.where(far, -1e9, 0)[None, None], "float32")
        g.constant("to_blocks", [-1, BLOCK, self.width])
        g.constant("to_text", [1, -1, self.width])

    def _layer(self, x: str, layer: int) -> str:
        g, at = self.g, f"layers.{layer}."
        y = x if layer == 0 else self._norm(x, f"{at}attn_norm")
        joined = self._tensor(f"{self.prefix}{at}attn.Wqkv.weight")
        n = self.width
        q, k, v = (
            self._times(y, f"{at}attn.{part}", joined[i * n : (i + 1) * n])
            for i, part in enumerate("qkv")
        )
        wide = layer % self.every == 0
        q, k = (
            g.add(
                "RotaryEmbedding",
                [z, self.places, f"cos{wide}", f"sin{wide}"],
                domain=MICROSOFT,
                num_heads=self.heads,
            )
            for z in (q, k)
        )
        y = self._attend([q, k, v]) if wide else self._attend_near(q, [k, v])
        y = self._times(y, f"{at}attn.Wo", self._tensor(f"{self.prefix}{at}attn.Wo.weight"))
        x = g.add("Add", [x, y])
        y = self._norm(x, f"{at}mlp_norm")
        joined = self._tensor(f"{self.prefix}{at}mlp.Wi.weight")
        half = joined.shape[0] // 2
        gate = g.add("Gelu", [self._times(y, f"{at}mlp.gate", joined[:half])], domain=MICROSOFT)
        y = g.add("Mul", [gate, self._times(y, f"{at}mlp.value", joined[half:])])
        y = self._times(y, f"{at}mlp.Wo", self._tensor(f"{self.prefix}{at}mlp.Wo.weight"))
        return g.add("Add", [x, y])

    def _attend(self, inputs: list[str]) -> str:
        return self.g.add("MultiHeadAttention", inputs, domain=MICROSOFT, num_heads=self.heads)

    def _attend_near(self, q: str, others: list[str]) -> str:
        """Attention between near tokens: each block sees itself and ``band`` on either side."""
        g = self.g
        q = g.add("Reshape", [g.add("Pad", [q, self.pad_queries]), "to_blocks"])
        k, v = (
            g.add(
                "Squeeze",
                [g.add("Gather", [g.add("Pad", [z, self.pad_keys]), self.grid], axis=1), "first"],
            )
            for z in others
        )
        y = g.add("Reshape", [self._attend([q, k, v, "", self.real, "near"]), "to_text"])
        return g.add("Slice", [y, "first", self.end, "second"])

    def _head(self, x: str, output: str, linears: list[tuple[str, str]]) -> int:
        g, size = self.g, 0
        for i, (layer, after) in enumerate(linears):
            matrix = self._tensor(f"{layer}.weight")
            size = matrix.shape[0]
            x = self._times(x, layer, matrix)
            bias = g.constant(f"{layer}.bias", self._tensor(f"{layer}.bias"), "float32")
            name = output if i == len(linears) - 1 else ""
            x = g.add("Add", [x, bias], name=name if after == "none" else "")
            if after == "gelu":
                x = g.add("Gelu", [x], name=name, domain=MICROSOFT)
            elif after in {"softmax", "sigmoid"}:
                options = {"axis": -1} if after == "softmax" else {}
                x = g.add(after.capitalize(), [x], name=name, **options)
            elif after != "none":
                raise ValueError(f"Unknown step after a layer: {after}")
        return size


def round_weights(source: Path, target: Path, keep: Sequence[str] = ()) -> None:
    """Round the weights to whole numbers, except in the nodes named in ``keep``."""
    quantization = import_module("onnxruntime.quantization")
    quantization.quantize_dynamic(
        source,
        target,
        weight_type=quantization.QuantType.QInt8,
        per_channel=True,
        reduce_range=True,  # 7 bits: see the top of this file
        nodes_to_exclude=list(keep),
        extra_options={"DefaultTensorType": import_module("onnx").TensorProto.FLOAT},
    )


def sensitive(full: Path, layers: int, samples: Sequence[Sequence[int]], count: int) -> list[str]:
    """Return the ``count`` feed-forward outputs that cost most when rounded."""
    np, runtime = import_module("numpy"), import_module("onnxruntime")
    names = [f"layers.{i}.mlp.Wo/out" for i in range(layers)]

    def hidden(path: Path) -> list[Any]:
        session = runtime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return [session.run(["hidden"], {"ids": np.array([ids])})[0] for ids in samples]

    exact = hidden(full)
    kept: list[str] = []
    with tempfile.TemporaryDirectory() as folder:
        trial = Path(folder) / "trial.onnx"

        def loss(keep: Sequence[str]) -> float:
            round_weights(full, trial, keep)
            pairs = zip(hidden(trial), exact, strict=True)
            return float(np.mean([np.square(a - b).mean() for a, b in pairs]))

        while len(kept) < count:
            rest = [name for name in names if name not in kept]
            kept.append(min(rest, key=lambda name: loss([*kept, name])))
    return kept


def _heads(items: Sequence[str]) -> list[Head]:
    out: list[Head] = []
    for item in items:
        output, _, steps = item.partition("=")
        pairs = [step.partition(":") for step in steps.split(",")]
        out.append((output, [(layer, after or "none") for layer, _, after in pairs]))
    return out


def main() -> None:
    """Read the command line."""
    parser = argparse.ArgumentParser(description="Make a small, fast ONNX file of an encoder.")
    parser.add_argument("weights", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prefix", default="", help="what the encoder's weight names start with")
    parser.add_argument("--head", nargs="*", default=[], metavar="OUTPUT=LAYER:AFTER,...")
    parser.add_argument(
        "--add", default="", metavar="TENSOR:ROW", help="add a row to the encoder output"
    )
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--sample", type=Path, nargs="*", default=[])
    parser.add_argument("--keep", type=int, default=3, help="layers to leave in full precision")
    parser.add_argument("--full", action="store_true", help="do not round anything")
    args = parser.parse_args()
    weights = import_module("safetensors.numpy").load_file(args.weights)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    model = _Encoder(weights, config, args.prefix, args.add).build(
        _heads(args.head), args.max_tokens
    )
    onnx = import_module("onnx")
    if args.full:
        onnx.save(model, args.out)
        return
    with tempfile.TemporaryDirectory() as folder:
        full = Path(folder) / "full.onnx"
        onnx.save(model, full)
        keep: list[str] = []
        if args.tokenizer and args.sample:
            tokenizer = import_module("tokenizers").Tokenizer.from_file(str(args.tokenizer))
            texts = [path.read_text(encoding="utf-8")[:1500] for path in args.sample]
            samples = [tokenizer.encode(text).ids for text in texts]
            keep = sensitive(full, config["num_hidden_layers"], samples, args.keep)
        round_weights(full, args.out, keep)
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.1f} MB, kept in full: {keep or 'none'}")


if __name__ == "__main__":
    main()
