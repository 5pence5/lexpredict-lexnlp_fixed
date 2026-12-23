# Checking the confidences

`cuad/` makes labelled extractions from 510 CUAD contracts with three ordinary extractors. `evaluate.py` measures and certifies on the dev half and applies the result to the test half. No company is in both.

```sh
tools/calibration/cuad/run.sh ...        # see cuad/README.md; about 40 minutes
uv run python tools/calibration/evaluate.py OUT --split check   # inside dev, for development
uv run python tools/calibration/evaluate.py OUT --split test    # 3 minutes on 4 cores
```

The test half was run once, on 2026-12-23, after the code was finished. If you change the method because of these numbers, they stop being a fair test. Use `check` while developing.

Two things to know when reading the results. About one label in ten is arguable, almost always a right claim marked wrong, so the real error rates are probably a little lower. And these extractors are stand-ins: their confidences say nothing about the package's own, which need labelled data of their own.
