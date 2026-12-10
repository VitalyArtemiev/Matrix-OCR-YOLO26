# Handoff: training the matrix detector on the second laptop

Written on 2026-12-10 by the agent that built the generator and the training set, on the
user's first laptop. It is meant for the agent that will run the training on the user's
second laptop (Windows, WSL installed, ZCode). That agent starts with no memory of this
project and should read this whole file before it acts. "I" in this file is the agent
that wrote it.

## 1. What is being asked of you

The user wants the first detector trained on this laptop. In this order:

1. Check this machine and report what you find (section 8): graphics card, driver,
   WSL, Python, memory, free disk. Do it before you propose anything.
2. Make sure the code and the training set are here and whole (section 3).
3. Propose a training plan to the user and wait for their yes. It should cover the
   open decisions in section 7, each with your recommendation. None of them has been
   decided, and the user likes to approve a plan before a long run.
4. Add the training code to the repository, run a short smoke test, then the real run.
5. Report the results as they are, including what is bad.

Never do any of these unless the user asks: commit or push; delete or overwrite
something that is not yours; change system-wide settings on Windows or in WSL (PATH,
drivers, services, global packages); start a paid cloud resource; a training run longer
than one night.

If this file disagrees with what you find on the machine, trust the machine and tell the
user.

## 2. The project

**Goal.** An Android app that must support API level 31. The user points the camera at
one matrix so that it fills the central square of the shot. One small detector draws a
box around the matrix and around everything inside it. The contents go to ordinary OCR
later.

**Plan.** A small YOLO26 object detector (Ultralytics), exported to LiteRT/TFLite for
the phone. No model has been trained yet, so this is the project's first training run
and the first real test of everything in section 4.

**Repository.** https://github.com/VitalyArtemiev/Matrix-OCR-YOLO26 (public).

- `master` holds only the data carried over from the old project: handwritten matrix
  crops and scanned pages. It is on GitHub.
- `generator` holds the image generator, its tests, the README and this file, and
  it is on GitHub. Work on this branch. If `git fetch origin` does not show it, or
  its README has no "Training set" section, stop and ask the user how to bring the
  code over. Do not rebuild that work from this file.
- The old project, https://github.com/VitalyArtemiev/Matrix-ML-OCR (2020), is kept as
  an archive. No trained weights were ever committed to it.

The README documents the generator. Read at least its "Classes" and "Training set"
sections.

## 3. What exists and where

### 3.1 The training set, `train_v0`

6,000 synthetic photographs, 832×832 JPEG, with exact labels. I built it on the first
laptop. It is not in git; the user copies it to this laptop. It is about 1.3 GB, or 2 GB
with the overlays and the sample sheets.

```
train_v0/
  dataset.yaml          train: images/train, val: images/val, and the twelve class names
  classes.txt           the class names, one per line
  images/train/         5,400 photographs          images/val/   600 photographs
  labels/train/         one YOLO .txt per photograph, same name; labels/val/ likewise
  overlays/train|val/   the photograph with its boxes drawn, for looking only
  json/                 one record per scene: what generated it, and every box
  sheets/               sample_01.jpg to sample_10.jpg, twelve scenes each
  index.json            every scene: number, split, group, font, file, classes
  summary.txt           counts
```

Everything except `overlays/` and `sheets/` is needed for training. The overlays let
you compare predictions with the truth by eye, and the JSON tells you why a scene is
labelled as it is (section 3.3).

Every scene is a matrix typeset with LaTeX, put on a page and photographed with a
simulated camera. The boxes come from the typesetter, so the labels are exact. All of
it is synthetic: there is no real photograph in the set.

Check the copy when it arrives; it is cheap:

- `images/train` has 5,400 `.jpg` files and `images/val` has 600. `labels/train` and
  `labels/val` have as many `.txt` files. `json` has 6,000 `.json` files. Every image
  opens and is 832×832.
- `summary.txt` begins with `6000 of 6000 scenes generated.` and shows the counts in
  section 5.
- The scene numbers run from 0 to 6003, with 349, 1925, 3570 and 5598 missing. That is
  intended: those four were replaced by the next number.

On the first laptop, a check that read only these files found no problem in 6,000
scenes. If a copy fails one of the lines above, it was damaged on the way: ask the
user to copy it again rather than patching it.

### 3.2 The example corpus, `corpus_v0`, and its contact sheets

100 fixed scenes, one per situation, with a contact sheet per group. It is the
fastest way to see what each class looks like, and it is not for training: a few
scenes show the same matrix in different styles on purpose.

The ten contact sheets are in the repository, in
`data/generated/corpus_v0/sheets/` (`brackets.jpg`, `separators.jpg`,
`misaligned.jpg`, `negatives.jpg`, `floats.jpg` and so on), so you can open them
without anything else being copied. Each shows photographs with their boxes drawn
and the class id at the top-left corner of each box; the key to the colours is at
the bottom. The scenes themselves, 44 MB, are not in git. The user can copy the
folder if you need to look at single ones.

### 3.3 One scene's record

`json/<name>.json` holds:

- `name`, `group` (`random`, `random_misaligned` or `random_negative`), `font`,
  `misaligned`;
- `camera`: `fill`, `rotation`, `perspective`, `offset`, `cut_off`, `overhang`, `blur`
  and the other settings of the simulated camera;
- `matrix`: its class, brackets, number of rows and columns, separators, and `cells`,
  each with its row, column, `latex`, `text`, `class`, and what makes it `other` or
  `unclear` if anything does;
- `distractors`: things that are present and must not be detected;
- `instances`: `class_id`, `class`, `box` as x0 y0 x1 y1 in pixels, and the cell for a
  member;
- `ignored`: boxes of distractors; `em_px`: the font size in the photograph.

## 4. The twelve classes

| Id | Class | Box around |
|---|---|---|
| 0 | `matrix_plain` | a well-framed matrix without brackets |
| 1 | `matrix_paren` | the same in `( )` |
| 2 | `matrix_bracket` | the same in `[ ]` |
| 3 | `matrix_bars` | the same in single bars |
| 4 | `matrix_double_bars` | the same in double bars |
| 5 | `misaligned_matrix` | a matrix that is too far, too crooked or cut off: one box for the whole of it |
| 6 | `vsep` | a vertical separator rule |
| 7 | `hsep` | a horizontal separator rule |
| 8 | `int_member` | a cell holding an integer |
| 9 | `frac_member` | a cell holding a stacked fraction, bar included |
| 10 | `float_member` | a cell holding a decimal number, point or comma included |
| 11 | `other_member` | a cell holding anything else, or one that cannot be read |

The user decided all of these rules:

- **A normal photograph.** The matrix fills 55 to 92% of the frame, is turned by at
  most 3°, has slight perspective, and stays at least 2% of the frame side away from
  every edge. It gets a box of its bracket class, and every member and separator gets
  its own box.
- **A misaligned matrix.** It is too far (it fills 18 to 45%), too crooked (6° to
  40°), under strong perspective, or cut by the frame edge. It gets one box for the
  whole matrix and no other box. The app will ask the user to line it up.
- **The gap.** Nothing is generated between the two ranges: 3 to 6° of turn, 45 to
  55% fill, 4 to 8% perspective.
- **Row matrices.** A matrix without brackets has at least two rows and two columns.
  A row matrix always has brackets and its entries are separated by spaces. It counts
  as a matrix.
- **Negatives.** These get no box at all: a bracketed single-row list with commas,
  whether of numbers or of letters; a letter list without commas; a set in braces such
  as `{1, 2, 3}`; `|x|`; an expression in parentheses such as `(a + b)`; ordinary text.
- **Members.** `float_member` covers a decimal number written with a dot or with a
  comma: one to three digits after the point, at most three before it, at most five in
  all (`5.5`, `123,4`, `12.345`, `1,234`). `other_member` covers symbols, expressions,
  slash fractions, functions, numbers in other forms, and cells made unreadable: a
  scribble, a blur no camera could produce, a struck-through entry.
- **Separators.** `vsep` and `hsep` boxes are padded to 16 px at the detector's 416 px
  input, which is 32 px in the 832 px photographs. In a dense matrix they overlap the
  boxes of the neighbouring cells. That is intended.
- **In the app.** An `other_member` still goes to OCR, with a warning, and that cell is
  left blank.

## 5. What is in the set

| Scenes | Count |
|---|---|
| total | 6,000 |
| well-framed matrices | 4,453 |
| misaligned matrices: 269 too far, 168 under strong perspective, 128 too crooked, 128 cut off | 693 |
| negatives, with no label | 854 |
| training part / validation part | 5,400 / 600 |

| Class | Boxes | Class | Boxes |
|---|---|---|---|
| `matrix_plain` | 891 | `misaligned_matrix` | 693 |
| `matrix_paren` | 899 | `vsep` | 767 |
| `matrix_bracket` | 870 | `hsep` | 580 |
| `matrix_bars` | 908 | `int_member` | 38,139 |
| `matrix_double_bars` | 885 | `frac_member` | 10,805 |
| | | `float_member` | 5,017 |
| | | `other_member` | 6,491 |

Facts that a training setup must respect:

- The photographs are 832×832. The detector is planned to run at 416 px, and the
  separator boxes were sized for that. The input size for training is open (section 7).
- The validation part is every tenth scene. It comes from the same generator as the
  training part. A good score there means "works on images like these", not "works on
  real pages".
- A misaligned scene has exactly one box. A negative scene has none, so its label file
  is empty.
- There are eight fonts, one of them handwriting-style. The page text around a matrix
  is Russian or English.
- Every matrix was drawn at random. Nothing is repeated on purpose.
- Of the 5,805 decimal cells in all scenes, 2,610 have one digit after the point,
  2,020 have two and 1,175 have three. That count includes the cells of misaligned
  matrices, which carry no box of their own, so it is larger than the 5,017 in the
  table.

What I checked on the finished set, from its files alone: every image has its label,
overlay and record; the labels agree with the records and lie inside their images; in
a normal scene no box is nearer than 17 px to the border; all 128 cut-off matrices
reach the border; no separator box is thinner than 31 px; every decimal cell keeps to
the limits in section 4. I also looked at the ten sample sheets, 120 scenes in all, and
found nothing wrong. I did not look at all 6,000 by eye.

## 6. Decisions the user has already made

Do not ask these again. Most are also in the README.

- One detector for all twelve classes, not separate models.
- The framing: one matrix in the central square of a close-up shot. Whole-page
  photographs are not the use case.
- The classes and their rules (section 4), including that a row matrix counts and a
  bracketed comma list does not.
- Decimal numbers are their own class, with the limits above.
- Normal means at most 3° of turn, misaligned starts at 6°. The user also asked that a
  matrix which is misaligned only by its tilt should mostly sit just past that limit:
  about 30% of them lie between 6° and 9°.
- Labels are exact because they come from the typesetter. The user needs exact borders
  only around integer and fraction cells: "We don't need precise borders around
  letters or blurry members, only ints and fractions." Decimal cells were added later,
  and I treat them like integers and fractions. Do not spend time on the borders of
  `other_member`.
- The training data is synthetic for now. Real handwritten matrices are a later plan.
- Training runs on this laptop, in WSL.

## 7. Open decisions: propose, do not assume

Each one comes with my suggestion. None has been tested by training, so treat every
suggestion as a guess to be measured.

1. **Model size.** The plan says "small". YOLO26 comes in five sizes for detection:
   `yolo26n` (2.4 million parameters), `yolo26s` (9.5 million), then m, l and x. My
   suggestion: start with `s` for accuracy, then train `n` as well to see what it costs,
   because the phone may need the smaller one.
2. **Input size.** 416 px is what the app will run. 832 px matches the files and gives
   the small member boxes twice as many pixels, at about four times the memory. My
   suggestion: train at 416, and try 832 once to see whether the score moves.
3. **Epochs and batch size.** Unknown for this set. My suggestion: run two or three
   epochs first to measure the time per epoch and the memory, then fix the length with
   the user. Expect to find the batch size by trial.
4. **Augmentations.** Some of Ultralytics' default and optional augmentations would
   create training examples that break the rules in section 4. Print the training
   settings of the installed version and check each one against this list:
   - a horizontal flip turns brackets the wrong way round, and a vertical flip puts
     fractions upside down; neither happens in a real shot;
   - a turn beyond 3° makes a normal matrix look misaligned;
   - perspective beyond the normal limit does the same;
   - shifts and scaling can push a matrix to the frame edge, where the rule says it
     becomes `misaligned_matrix`;
   - mosaic cuts matrices at tile borders and mixes scenes, so a cut matrix would carry
     normal labels; in Ultralytics, `close_mosaic` switches it off only for the last
     epochs.
   My suggestion: switch these off or keep them inside the limits, and say so in the
   plan you give the user. Changes of colour, brightness, blur and noise are safe: the
   set already varies them.
5. **The separator classes are rare.** 767 and 580 boxes against 38,139 integers. My
   suggestion: look at their per-class scores first. If they are weak, the set needs
   more separators: raise their rates in `random_matrix` in `tools/matrix_spec.py` and
   rebuild the set, which takes about 25 minutes where LaTeX is installed. Ask the user
   first; they have not confirmed those rates.
6. **The gap between normal and misaligned.** The user once asked whether the gap is
   needed at all. I advised keeping it, because the detector is uncertain right at a
   threshold, and that advice is not confirmed. Where its decision really falls is
   unknown. Measure it: report how the errors change with the turn of the matrix
   around 3° and 6°, with the fill around 45% and 55%, and with the distance to the
   frame edge.
7. **What to report.** My suggestion: the mean average precision overall and per
   class, and counts of the mistakes that matter for this app on the validation part: a
   normal matrix taken for misaligned and the reverse; a negative with any box; member
   boxes outside their matrix box. Show several of the worst scenes with the predictions
   drawn next to the overlays.
8. **The validation is not real.** The repo also holds real material that no model has
   seen: 333 handwritten matrix crops with LaTeX transcriptions, and 74 scanned
   textbook pages, 27 of them with matrix boxes. They are full pages, not the app's
   framing. My suggestion: call the validation score what it is, a check on images
   like the training images, and agree with the user on a test with real photographs
   before anyone trusts the model.
9. **Export to LiteRT.** On 2026-12-10 the Ultralytics export page listed
   `format="litert"`, which writes a `.tflite` file, and stated no platform requirement
   for it. On 2026-12-09 I noted that this export needed a Linux side such as WSL; I
   did not check that. My suggestion: export from WSL after training, and try the
   result on a phone early.
10. **Licence.** The Ultralytics documentation says that YOLO26 code and models are
    under AGPL-3.0 or the Ultralytics Enterprise licence, and that a closed-source
    product needs the Enterprise licence. Whether the app will be open source is the
    user's decision. Raise it once, early, before work depends on it.

## 8. Setting up on this laptop

WSL is installed; the user said so. None of the rest was verified from the first
laptop, so every line below is a check: run it, read the answer, report it.

1. In WSL: the distribution and its release (`cat /etc/os-release`), memory and free
   disk (`free -h`, `df -h`). From PowerShell: `wsl -l -v`, which shows the WSL version.
2. The graphics card: `nvidia-smi` inside WSL. On 2026-12-09 the user mentioned a
   laptop with an RTX 5070 Laptop GPU with 8 GB, and I assume this is that laptop. WSL
   uses the Windows driver, so no Linux driver is installed inside it. If `nvidia-smi`
   fails, stop and tell the user; the driver on Windows is theirs to fix.
3. Python 3.10 or newer, in a virtual environment inside the repository. `.venv/` is
   already in `.gitignore`.
4. PyTorch with CUDA support. A note of mine from 2026-12-09, not verified: cards of
   the RTX 50 generation need a PyTorch build with CUDA 12.8 or newer, and an older
   build installs but fails with "no kernel image is available". So do not stop at
   `torch.cuda.is_available()`: run a small matrix multiplication and a convolution on
   the GPU and look at the result.
5. Ultralytics, which brings YOLO26. Record the exact versions of everything you
   installed, in the repository next to `requirements.txt`.
6. Put the training set inside the WSL filesystem, for example under the home
   directory, and not under `/mnt/c`. WSL reads Windows drives slowly, and training
   reads every image many times. If in doubt, measure the difference.
7. `dataset.yaml` in `train_v0` uses paths relative to its own folder, so the set
   works wherever it is placed. If it lives outside the repository, pass its path to
   the training; do not edit the files that are in git for that.
8. Training output goes to `runs/`, which is in `.gitignore`.

## 9. How the user likes to work

- They approve a plan before a long or risky piece of work, and they read
  explanations: say what the problem was and how it was fixed, in plain words.
- Nothing is committed or pushed unless they ask for it. When they ask, commit on a
  branch and say what you did.
- Before anything is deleted or overwritten, look at it first, as a separate step from
  the deleting.
- They report honestly and expect the same: a failed test, a skipped step or a bad
  score is stated as it is.
- They do not like long detours. Precise boxes matter for integers, fractions and the
  later decimal cells only.
- They asked whether repeated matrices would appear often in the training data. My
  reading, not their words, is that they do not want repeated content in training data.
- On the first laptop, TinyTeX was installed for the user only and `PATH` was left
  alone. Keep to the same spirit here: no system-wide change without asking.

## 10. History worth knowing

- The generator had two defects in its boxes, both fixed before this set was built.
  Member boxes took in the ink of the row above them; the user saw the fix and said
  "Looks perfect". A unit mistake in the camera step made separator boxes too thick,
  pushed 2.5% of normal matrices over the frame edge and misplaced cut-off ones.
- The user has not yet reviewed the `float_member` class, the training set, or the
  thinner separator boxes.
- I once told the user where the detector's decision between normal and misaligned
  would fall, got it backwards, and corrected it the same day. Nothing is known about
  where that decision falls; only training will show it.

## 11. First message to give the agent

> Read `HANDOFF.md` in this repository completely, then do section 1 step 1: check this
> machine and report. The repository is at `<path>` and the training set is at
> `<path to train_v0>`. Install nothing and start no training until I have seen your
> report and your plan.

## 12. Where to read more

- The README: its "Classes", "What varies" and "Training set" sections.
- The contact sheets of the example corpus, `data/generated/corpus_v0/sheets/`.
- `train_v0/summary.txt` and `train_v0/index.json`.
- Ultralytics documentation, read on 2026-12-10:
  https://docs.ultralytics.com/models/yolo26/ and https://docs.ultralytics.com/modes/export/
