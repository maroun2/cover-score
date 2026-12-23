# cover-score

Deterministic checks for children's book covers built for Amazon KDP: the front
image, the LaTeX source and the built PDF. No model calls, no network.

## Install

Needs Python 3.8+. `--pdf` also needs `pdftotext` from Poppler
(`apt install poppler-utils`, `brew install poppler`, `nix shell nixpkgs#poppler-utils`).

```bash
pip install .
```

## Use

```bash
cover-score --image front.png
cover-score --tex cover/cover.tex
cover-score --pdf cover/cover.pdf --tex cover/cover.tex
cover-score --image front.png --tex cover.tex --pdf cover.pdf
```

`cover-score front.png` is the same as `--image front.png`.

## Reading the result

- Each check prints its points. A check that could not verify anything prints
  `skip` and is left out of both the score and the maximum, so read the list of
  skipped checks before trusting a high percentage.
- `CRITICAL WARNINGS` lists defects that should block publishing.
- Exit code 0: the requested checks ran (whatever the score). 1: bad input.
  2: the PDF checks could not run (for example `pdftotext` is missing).

The image thresholds are heuristics chosen for children's book covers, not KDP
rules. The score helps compare drafts; it does not replace looking at the cover.

## Test

```bash
python -m unittest discover -s tests
```

The PDF tests are skipped when `pdftotext` is not on `PATH`.
