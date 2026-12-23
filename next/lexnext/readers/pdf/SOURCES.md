# Sources

No code, word list, table or model weight was copied into this folder. The lists of small words, heading words and prefixes in the code were written by hand for this package. The contracts that `tools/synth.py` makes, with every name in them, are invented.

## Libraries, installed by the user and not bundled (checked 23 December 2026)

| Library | Needed for | Licence | Address |
|---|---|---|---|
| pypdfium2, with PDFium | every PDF | BSD-3-Clause or Apache-2.0 | https://github.com/pypdfium2-team/pypdfium2 |
| RapidOCR, which brings the PP-OCRv6 small models | scans | Apache-2.0; the models are Apache-2.0 at PaddlePaddle, and the copies in the wheel carry no statement of their own | https://github.com/RapidAI/RapidOCR |
| ONNX Runtime | scans | MIT | https://github.com/microsoft/onnxruntime |
| OpenCV, headless | scans | Apache-2.0; its wheels bundle FFmpeg, which is LGPL | https://github.com/opencv/opencv-python |
| NumPy | scans | BSD-3-Clause | https://github.com/numpy/numpy |
| PaddleOCR-VL 1.8, a model that the user may run beside the reader | bad scans, optional | Apache-2.0, as its model card says | https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF |
| llama.cpp, a server for such models | bad scans, optional | MIT | https://github.com/ggml-org/llama.cpp |
| RapidFuzz, ReportLab | the benchmark tools only | MIT; BSD-3-Clause | https://github.com/rapidfuzz/RapidFuzz |

Tools that were only compared, because their licences or model terms do not suit an MIT package: PyMuPDF (AGPL), Marker and Surya (Datalab model licence), OCRia-nano (its own licence, which bars training on its output), MinerU (Apache-2.0 with added conditions).
