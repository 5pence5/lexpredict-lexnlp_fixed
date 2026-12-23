# Sources

- Field numbers in `onnxfile.py`: [onnx.proto](https://github.com/onnx/onnx/blob/main/onnx/onnx.proto), Apache-2.0, read 2026-12-23. Only the numbers are used.
- The network that `tools/shrink.py` writes follows the ModernBERT design ([paper](https://arxiv.org/abs/2412.13663)) and was checked against the implementation in Hugging Face Transformers (Apache-2.0). No code was copied.
- No model or training text is in this folder.
