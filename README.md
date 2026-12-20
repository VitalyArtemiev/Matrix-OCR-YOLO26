# Matrix-OCR-YOLO26

Detecting matrices in camera images on Android, as the first step of matrix OCR.
The plan is a small YOLO26 detector exported to LiteRT (TFLite). It replaces
[Matrix-ML-OCR](https://github.com/VitalyArtemiev/Matrix-ML-OCR) (2020), which is kept
as an archive.

## Layout

- `data/handwritten/`: 333 handwritten matrix crops converted from InkML. Each has a
  LaTeX transcription in the `.txt` file with the same name at the top level of this
  folder (`11_em_76.inkml.png` goes with `11_em_76.txt`). `single/` holds the 166 crops
  that contain exactly one matrix. The other 167 are at the top level: 82 with one
  matrix and 85 with several. 45 further transcriptions have no image.
- `data/pages/`: 74 scanned textbook pages. `JF/` has 27 of them annotated with matrix
  boxes in Pascal VOC XML. `Methods/` is unannotated.
- `data/printed_samples/`: 8 LaTeX-rendered matrices from the old project, kept as
  reference samples.

The data is copied unchanged from the old project.

## Known issues in the data

- In `data/pages/JF`, 26 of the 226 boxes have swapped height coordinates and 2 have
  swapped width coordinates.
- All 27 annotated pages are full pages of 1240×1754 pixels. The app will frame a single
  matrix instead, so these pages are not in the framing the detector will see.
- In generated scenes, the share of the frame a matrix fills is not exact when the
  camera has perspective: up to about 3% more than asked for in a normal scene, and up
  to a sixth off in a misaligned one with strong perspective, because the step that
  fits the matrix to the frame (`fit_to_frame` in `tools/compose.py`) measures it a
  little off-centre. Printed and handwritten scenes share that step, so both have it.

## Generator

`tools/` makes training images: a matrix typeset with LaTeX or written by hand from
MNIST digits, put on a page and photographed with a simulated camera. Every box comes
from the typesetter or from the drawing, so the labels are exact.

### Setup

Printed matrices need LaTeX (steps 2 to 4); handwritten ones need only MNIST,
under *Handwritten matrices* below.

1. Python 3.10 or newer: `python -m venv .venv`, then
   `.venv/Scripts/pip install -r requirements.txt`.
2. [TinyTeX](https://yihui.org/tinytex/), installed per user without administrator
   rights. It is called by its full path, so `PATH` is left alone. Another TeX can be
   named with the `TEXBIN` environment variable.
3. The TeX packages the fonts need:
   `tlmgr install $(python -m tools.check_tex --packages)`.
4. `python -m tools.check_tex` typesets a test matrix in every font and says which
   ones work. The dataset is built with those; a font that fails is dropped.

The surrounding page text uses the fonts that come with Windows.

### Build

    python -m tools.make_dataset corpus --out data/generated/corpus_v0

The corpus is 100 fixed scenes that together cover every class and every variation
below. Each scene is seeded from its name, so the output is repeatable. The folder
must be new or empty.

| Folder | Content |
|---|---|
| `images/` | 832×832 JPEG, twice the 416 px the detector sees |
| `labels/` | YOLO labels: class, centre and size of each box |
| `json/` | the whole scene: matrix, cells, camera settings, every box and the cell it belongs to |
| `overlays/` | the image with its boxes drawn; each box has its class id at the top-left corner |
| `sheets/` | contact sheets, one per group, to review the corpus; the key to the colours is at the bottom |
| `summary.txt`, `index.json` | counts per class and group, and the list of scenes |

`pytest` runs the unit tests. The ones that typeset are skipped when LaTeX is not
installed.

### Training set

    python -m tools.make_dataset random --count 6000 --out data/generated/train_v0

Scenes drawn at random with the variations above. Each is seeded from its number,
so the set is repeatable and any scene can be built again on its own:
`matrix_000123`, `misaligned_000123`, `negative_000123`. About 73% of the scenes
show a well-framed matrix, 12% a misaligned one and 15% something that must not
be detected.

| Folder | Content |
|---|---|
| `images/train`, `images/val` | the photographs; every tenth number goes to `val` |
| `labels/train`, `labels/val` | their YOLO labels |
| `overlays/train`, `overlays/val` | the image with its boxes drawn |
| `json/` | the whole scene, as in the corpus |
| `sheets/` | ten sample sheets of twelve scenes each, spread over the set |
| `classes.txt`, `dataset.yaml` | the class names, and the description Ultralytics trainers read |
| `index.json`, `summary.txt` | every scene with its number, part and classes; counts per class and group |

A scene is written only when it passes the checks: every box inside the image,
members matching the matrix's cells, a normal matrix at least 2% clear of the
frame's edge, a cut-off matrix reaching that edge, separators boxed as long,
padded lines. One that fails is replaced by the next number, so numbers can be
missing; `summary.txt` lists them and why.

A run that stops early is finished with `--resume`. `--seed` sets the first
number, `--val-every` the part of the scenes that goes to `val` (`0` for a single
part, and no `dataset.yaml`), `--no-overlays` leaves out the overlays and the
sample sheets.

### Classes

| Id | Class | Box around |
|---|---|---|
| 0 | `matrix_plain` | a well-framed matrix without delimiters |
| 1 | `matrix_paren` | the same in `( )` |
| 2 | `matrix_bracket` | the same in `[ ]` |
| 3 | `matrix_bars` | the same in single bars |
| 4 | `matrix_double_bars` | the same in double bars |
| 5 | `misaligned_matrix` | any matrix that is too far, too crooked or cut off; one box for the whole of it |
| 6 | `vsep` | a vertical separator rule |
| 7 | `hsep` | a horizontal separator rule |
| 8 | `int_member` | a cell holding an integer |
| 9 | `frac_member` | a cell holding a stacked fraction, rule included |
| 10 | `float_member` | a cell holding a decimal number, point or comma included |
| 11 | `other_member` | a cell holding anything else, or something unreadable |

A matrix without delimiters has at least two rows and two columns. A row matrix is
delimited and its numbers are separated by spaces. A single-row list with commas is
not a matrix and gets no label, whether it holds numbers or letters. Neither do
letter lists, sets in braces, `|x|`, expressions in parentheses and ordinary text.

Separator boxes are 16 px thick at the detector's 416 px input, so in a dense matrix
they can overlap the boxes of the neighbouring cells.

### What varies

- **Brackets**: the five types, equally likely.
- **Shape**: 1 to 6 rows and columns, row and column matrices, dense 6×6.
- **Content**: integers, stacked fractions, decimal numbers, and `other_member` cells:
  symbols with subscripts, Greek letters, letter styles, expressions, functions,
  slash fractions and other number forms.
- **Unclear cells**, which are also `other_member`: glyphs printed on top of each
  other, a scribble, a blur that no camera could produce, a struck-through entry.
- **Fractions** in two looks: full size, and the small style LaTeX gives inside a
  matrix by default. Rows of full-size fractions come set tight, as LaTeX sets
  them, or with room added.
- **Decimal numbers** (`float_member`): with a dot or with a comma, one notation
  per matrix. One to three digits after the point, mostly one or two; at most
  three before it and at most five in all (`123.45`, `12,345`, `1,234`); a minus
  sign as for integers.
- **Separators**: vertical, horizontal, both, with and without extra space around
  the rule.
- **Framing**: turn of up to 3°, slight perspective, and the misaligned cases:
  fill of 18 to 45% of the frame, 6 to 40°, strong perspective, or cut by the
  edge (3 to 45% of its width outside the frame).
  In random runs a crooked matrix is mostly a little too crooked: 30% of these
  tilt by 6 to 9° and 43% by 6 to 12°. Between the two ranges nothing is
  generated (3 to 6°, 45 to 55% fill, 4 to 8% perspective), so the detector is
  never asked to tell apart shots that look alike.
  Tilt is kept small because the detector gives upright boxes: at 8° a matrix box
  is 16% larger than need be, and cells one above the other start to overlap.
- **Camera**: defocus and motion blur, low light, noise, glare, shadow, colour
  cast, JPEG quality.
- **Paper**: white, cream, grey and yellow, plain, ruled and grid.
- **Fonts**: Computer Modern, Latin Modern, Times, STIX Two, Kp-fonts, Palatino,
  Libertine, and one handwriting-style font.
- **Around the matrix**: a page of Russian or English text, and sometimes a list
  or a set that must not be detected.

### Code

| File | Purpose |
|---|---|
| `tools/matrix_spec.py` | what a scene contains, the classes, and the random sampler used for large runs |
| `tools/other_content.py` | the content of `other_member` cells and the effects that make a cell unclear |
| `tools/tex_fonts.py` | the fonts and the TeX packages they need |
| `tools/render_tex.py` | LaTeX from a spec, and the boxes read back from TeX and from the ink |
| `tools/compose.py` | paper, text, the camera, and the mapping of every box into the photo |
| `tools/corpus.py` | the fixed list of coverage scenes |
| `tools/handwriting.py` | the pen: MNIST digits brought to a pen's thickness, and the marks and lines drawn as strokes |
| `tools/handcompose.py` | handwritten pages: what they hold, the random sampler, the coverage list, pen colour, paper and the camera |
| `tools/check_tex.py` | which fonts work on this machine |
| `tools/make_dataset.py` | the command that writes a dataset, for printed or handwritten scenes, and the checks every scene must pass |
| `tools/evaluate_handwritten.py` | runs an exported detector on the handwritten crops in `data/handwritten` and counts what it gets right |
| `tools/train.py` | trains the detector with Ultralytics' trainer, with the augmentations off that break the rules |
| `tools/merge_sets.py` | writes one description for several training sets, so that they are trained on together |
| `tools/evaluate.py` | judges a trained detector on the validation part of a set: scores, the mistakes that matter in the app, the worst scenes |

Generated datasets, training output and model files are not committed, with one
exception: the ten contact sheets of the coverage corpus, in
`data/generated/corpus_v0/sheets/`, which show every class and variation without
building anything. See `.gitignore`. The coverage corpus itself is in
`data/generated/corpus_v0` and the first training set, 6,000 scenes, in
`data/generated/train_v0` (2 GB with its overlays); both are built locally.

### Handwritten matrices

The printed sets taught the first detector nothing about a pen. On the 333
handwritten crops in `data/handwritten` it found most lone matrices but called a
sixth of them misaligned and gave most cells the wrong class. So matrices are
also written by hand, in a second generator that needs no LaTeX.

1. `python -m tools.handwriting fetch` downloads MNIST into
   `data/downloads/mnist/` (12 MB, each file checked against its published
   checksum; git ignores the folder).
2. Build as for printed matrices, with `handwritten` before the kind of set:

       python -m tools.make_dataset handwritten corpus --out data/generated/handwritten_corpus_v0
       python -m tools.make_dataset handwritten random --count 6000 --out data/generated/handwritten_v0

   `--mnist` names another folder. `random` takes the same flags as above.

The coverage corpus is 46 fixed pages in nine groups, one contact sheet each:
`brackets`, `numbers`, `shapes`, `separators`, `pens`, `paper`, `misaligned`,
`negative` and `sizes`. The folders and the files are as for the printed corpus.
A training set has the same layout and the same parts, 73% matrices, 12%
misaligned and 15% of what must not be detected. The detector is trained on it
together with the printed set; see *Training the detector*.

**How a page is made.** The size, the brackets and the numbers of a matrix are
drawn as for a printed one. Each digit is an MNIST digit of that value, chosen
for a stroke about as thick as the pen, enlarged along its outline and brought to
the pen's thickness. A dot, a comma, a minus sign, a delimiter, a fraction bar
and a separator rule are strokes of a round-nibbed pen. No stroke is straight:
each takes a slow wave across its course, the tips and turns of a delimiter are
drawn one by one, and the two lines of a double bar are drawn one after the
other, each with its own length and sway. The ink takes the colour of the pen,
the page is paper with its printed lines, and the camera code of the printed
sets takes the photo: light, shade, blur, noise, rotation, perspective, JPEG.

**What varies.**

- **Pens**: blue 40%, black 30%, pencil 20%, green 5%, red 5%, in shades that
  differ a little from page to page. A stroke is 0.05 to 0.195 of the height of
  a digit, mostly near the fine end.
- **Paper**: squared with light-blue lines (40%) or grey ones (40%), ruled (10%),
  plain (10%); white, cream, grey or yellow. On 70% of the squared pages the
  columns and rows of the matrix sit in the squares, give or take a little; on
  the other pages the numbers are written anywhere.
- **Content**: integers, stacked fractions in both looks, and decimal numbers
  with a dot or with a comma, in the proportions of the printed set. Nothing
  else is written by hand, so a handwritten set has no `other_member`.
- **Sizes and shapes, separators, framing and camera**: as above.
- **What must not be detected**: a row of numbers with commas inside `( )`,
  `[ ]` or `| |`, and bare numbers in a row or in a column. No text is printed
  around a matrix.
- **Validation part**: the pages of `val` are written with the test digits of
  MNIST and the others with its training digits, so the two parts share no
  handwriting.

In `index.json` and in the records, `font` names the pen, as `blue pen`. A
record also has a `handwriting` block: the thickness and the unsteadiness of the
pen, the paper, and the side of a square of that paper in pixels.

`tools/evaluate_handwritten.py` runs an exported detector on the handwritten
crops, which have a transcription but no boxes, and counts whether a matrix is
found, with the right brackets and the right number of members of the right
kinds:

    python -m tools.evaluate_handwritten run --model weights/YOLO26/best.tflite --out runs/handwritten-check

It needs the LiteRT runtime, `pip install ai-edge-litert`, which the generator
does not.

## Training the detector

`tools/` also trains the detector, judges a trained one and exports it for the
phone. They need the environment of `requirements-train.txt`, which has
`requirements.txt` in it.

    python -m tools.train --model yolo26n --data <a training set>/dataset.yaml
    python -m tools.evaluate --weights runs/<the run>/weights/best.pt --data <the same path>

Training starts from the COCO weights of the model, at 416 px, the side the app
uses. Under WSL, the set should be on the Linux filesystem, where its images are
read many times faster than from a Windows drive. The trainer's defaults would
change the photographs in four ways that break the rules of the classes: mosaic
cuts matrices, a horizontal flip turns brackets the wrong way round, and shifts
and scaling can make a matrix misaligned. `tools/train.py` switches these off
and keeps the changes of colour and brightness. Everything else is the default
of Ultralytics. The output goes to `runs/`, which git ignores.

`tools/evaluate.py` writes `evaluation/` next to the weights: the mean average
precision per class; the scenes with each mistake that matters in the app; how
often the detector takes a well-framed matrix for a misaligned one and the
reverse, by turn, by fill and by distance from the frame edge; and pictures of
the worst scenes, the truth on the left and the predictions on the right.

To train on both sets together, the printed and the handwritten one, write one
description that names them all:

    python -m tools.merge_sets --out ~/data/both_v0/dataset.yaml ~/data/train_v0 ~/data/handwritten_v0

The sets stay where they are: the description lists the training and the
validation folders of each. `tools/evaluate.py` judges one set at a time, so run
it on each set's own `dataset.yaml` with the same weights, and give the second
run another `--out`. `HANDOFF.md` goes through the whole procedure step by step.

For the phone, the detector is exported to LiteRT. That needs a second
environment, `requirements-export.txt`: its library wants a PyTorch older than
the one the training uses, and would replace the CUDA libraries of that
environment.

    yolo export format=litert model=runs/<the run>/weights/best.pt imgsz=416

The result is `best.tflite` next to the weights. `tools/evaluate.py` runs on that
file too, which shows that it works before it goes to the phone. It finds the
same boxes as the PyTorch model, and the counts of mistakes are the same. Only
the mean average precision differs: Ultralytics validates a LiteRT file through
another path than a PyTorch model and reports a higher score for it, which is
not comparable with the PyTorch model's.
