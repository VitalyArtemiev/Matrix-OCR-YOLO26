# Handoff: training the matrix detector a second time, on printed and handwritten pages

Written on 2026-12-10 by the agent that built the generator and the first training set, on the
user's first laptop, for the agent that would run the first training on the user's second laptop
(Windows, WSL installed, ZCode). Rewritten on 2026-12-21 by the same agent for the second
training. That agent has never seen the second laptop: everything this file says about it comes
from the files the first training left there, which the user copied to the first laptop. "I" in
this file is the agent that wrote it. Read the whole file before you act.

## 1. What is being asked of you

The user wants the detector trained a second time, on two sets together: printed matrices and
handwritten ones. In this order:

1. Bring the repository up to date and make sure both training sets are here and whole (section 3).
2. Write the description that puts both sets in one (section 8, step 3) and propose a training
   plan to the user. Wait for their yes. The route is decided (section 6); the plan covers what
   is still open (section 7). The user likes to approve a plan before a long run.
3. Run a short smoke test and read what the trainer says about the set, then the real run.
4. Judge the result on the validation part of each set and on the real handwritten crops
   (section 7). Report the results as they are, including what is bad.
5. Export the model to LiteRT as before, and tell the user which files to copy to the first laptop.

Never do any of these unless the user asks: commit or push; delete or overwrite something that
is not yours; change system-wide settings on Windows or in WSL (PATH, drivers, services, global
packages); start a paid cloud resource; a training run longer than one night.

If this file disagrees with what you find on the machine, trust the machine and tell the user.

## 2. The project and where it stands

**Goal.** An Android app that must support API level 31. The user points the camera at one matrix
so that it fills the central square of the shot. One small detector draws a box around the matrix
and around everything inside it. The contents go to ordinary OCR later.

**Plan.** A small YOLO26 object detector (Ultralytics), exported to LiteRT/TFLite for the phone.

**What has happened so far.**

- Around 2026-12-11, on the second laptop: the first training, on `train_v0`, which holds printed
  matrices only. Its main model is `yolo26n-416`: mAP50 0.956 on the set's validation part.
- 2026-12-20, on the first laptop: that model, exported to LiteRT, was tried on the user's 333 real
  handwritten matrix crops. It finds most of the matrices, but calls a sixth of them misaligned and
  gives most cells the wrong class (section 10). The training data is the reason: one
  handwriting-style font, and nothing written by hand.
- 2026-12-20 and 21, on the first laptop: a second generator, for handwritten pages, built from
  the digits of MNIST. The user approved its preview ("LGTM"), and the 6,000-page set
  `handwritten_v0` was built.
- Now: the second training, on both sets together.

**Repository.** https://github.com/VitalyArtemiev/Matrix-OCR-YOLO26 (public). `master` holds
everything: the data carried over from the old project, the generator for printed and handwritten
matrices, the training and evaluation code, the README and this file. Work on `master`. After
`git pull`, `tools/merge_sets.py` and `tools/handwriting.py` must be there. If they are not, the
code is not up to date: stop and ask the user. Do not rebuild any of this work from this file.

The old project, https://github.com/VitalyArtemiev/Matrix-ML-OCR (2020), is kept as an archive.
No trained weights were ever committed to it.

The README documents the generator and the training. Read at least its "Classes", "Training set",
"Handwritten matrices" and "Training the detector" sections.

## 3. What exists and where

### 3.1 The two training sets

Neither set is in git; the user copies them. Both have the same layout:

```
train_v0/ or handwritten_v0/
  dataset.yaml          train: images/train, val: images/val, and the twelve class names;
                        the paths are relative to the file's own folder
  classes.txt           the class names, one per line
  images/train/         5,400 photographs          images/val/   600 photographs
  labels/train/         one YOLO .txt per photograph, same name; labels/val/ likewise
  overlays/train|val/   the photograph with its boxes drawn, for looking only
  json/                 one record per scene: what generated it, and every box
  sheets/               sample_01.jpg to sample_10.jpg, twelve scenes each
  index.json            every scene: number, split, group, font, file, classes
  summary.txt           counts
```

Everything except `overlays/` and `sheets/` is needed for training. The overlays let you compare
predictions with the truth by eye, and the JSON tells you why a scene is labelled as it is
(section 3.3).

| | `train_v0` | `handwritten_v0` |
|---|---|---|
| what a scene is | a matrix typeset with LaTeX on a page, with text around it | a matrix written by hand from MNIST digits, on paper with its printed lines |
| scenes | 6,000, numbered 0 to 6003; 349, 1925, 3570 and 5598 are missing | 6,000, numbered 0 to 5999, none missing |
| well-framed / misaligned / without a matrix | 4,453 / 693 / 854 | 4,455 / 693 / 852 |
| `other_member` boxes | 6,491 | none: nothing unclear is written by hand |
| `font` in a record | the font that typeset the matrix | the pen that wrote the page, as `blue pen` |
| size | 1.3 GB, 2 GB with the overlays and the sample sheets | about 1.2 GB, 2 GB with the overlays and the sample sheets |

The missing numbers are intended: those scenes failed their checks and the next number took their
place.

All of it is synthetic: neither set holds a real photograph. The labels are exact, because they
come from the typesetter or from the drawing of the pen.

A handwritten page: every digit is an MNIST digit of that value, brought to the thickness of the
pen; a dot, a comma, a minus sign, a bracket, a fraction bar and a separator rule are strokes of a
pen that wobble a little. The pens are blue, black, pencil, green and red. The paper is squared,
with blue or grey lines, ruled, or plain; on most of the squared pages the numbers sit in the
squares. Nothing is printed around a matrix. What must not be detected is a row of numbers with
commas inside `( )`, `[ ]` or `| |`, or bare numbers in a row or in a column. The validation part
is written with the test digits of MNIST and the training part with its training digits, so the
two parts share no handwriting. The README's "Handwritten matrices" section has the details.

Where they are on this laptop. The first run's `args.yaml` names the printed set at
`/home/marina/data/train_v0`. `handwritten_v0` is to go next to it, at
`/home/marina/data/handwritten_v0`. It is the user who copies it there, from the first laptop.

Check both copies once they are there; it is cheap:

- `images/train` has 5,400 `.jpg` files and `images/val` has 600, in each set. `labels/train` and
  `labels/val` have as many `.txt` files. `json` has 6,000 `.json` files. Every image opens and is
  832×832.
- `summary.txt` begins with `6000 of 6000 scenes generated.` and shows the counts in section 5.
- The `index.json` of `handwritten_v0` holds the numbers 0 to 5999.

On the first laptop, checks that read only these files found no problem in either set. If a copy
fails one of the lines above, it was damaged on the way: ask the user to copy it again rather than
patching it.

### 3.2 The example corpora and their contact sheets

`corpus_v0` (100 printed scenes) and `handwritten_corpus_v0` (46 handwritten pages) are fixed
lists, one scene per situation, with a contact sheet per group. They are the fastest way to see
what each class looks like, and they are not for training.

The ten printed sheets are in the repository, in `data/generated/corpus_v0/sheets/`, so you can
open them without anything being copied. The nine handwritten sheets are not in git. They are in
`handwritten_corpus_v0/sheets/` (`brackets.jpg`, `numbers.jpg`, `shapes.jpg`, `separators.jpg`,
`pens.jpg`, `paper.jpg`, `misaligned.jpg`, `negative.jpg`, `sizes.jpg`), and the whole folder is
18 MB if the user copies it. Each sheet shows photographs with their boxes drawn and the class id
at the top-left corner of each box; the key to the colours is at the bottom.

### 3.3 One scene's record

`json/<name>.json` holds:

- `name`, `group` (`random`, `random_misaligned` or `random_negative`), `font`, `misaligned`;
- `camera`: `fill`, `rotation`, `perspective`, `offset`, `cut_off`, `overhang`, `blur` and the
  other settings of the simulated camera;
- `matrix`: its class, brackets, number of rows and columns, separators, and `cells`, each with
  its row, column, `latex`, `text`, `class`, and what makes it `other` or `unclear` if anything
  does;
- `distractors`: things that are present and must not be detected. A handwritten page has none,
  and a page without a matrix has `listing` instead: the numbers it shows;
- `instances`: `class_id`, `class`, `box` as x0 y0 x1 y1 in pixels, and the cell for a member;
- `ignored`: boxes of what must not be detected; `em_px`: the font size in the photograph, or the
  height of a digit on a handwritten page;
- on a handwritten page, `handwriting`: `nib_em`, `gap_em`, `wobble_em` and `lean_deg`, the pen
  and its hand; `pen`, `ruling` and `seated`, the paper and whether the numbers sit in its
  squares; `digits`, `MNIST, train part` or `MNIST, test part`; and `square_px`.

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

- **A normal photograph.** The matrix fills 55 to 92% of the frame, is turned by at most 3°, has
  slight perspective, and stays at least 2% of the frame side away from every edge. It gets a box
  of its bracket class, and every member and separator gets its own box.
- **A misaligned matrix.** It is too far (it fills 18 to 45%), too crooked (6° to 40°), under
  strong perspective, or cut by the frame edge. It gets one box for the whole matrix and no other
  box. The app will ask the user to line it up.
- **The gap.** Nothing is generated between the two ranges: 3 to 6° of turn, 45 to 55% fill, 4 to
  8% perspective.
- **Row matrices.** A matrix without brackets has at least two rows and two columns. A row matrix
  always has brackets and its entries are separated by spaces. It counts as a matrix.
- **Negatives.** These get no box at all: a bracketed single-row list with commas, whether of
  numbers or of letters; a letter list without commas; a set in braces such as `{1, 2, 3}`;
  `|x|`; an expression in parentheses such as `(a + b)`; ordinary text; and, by hand, a column of
  bare numbers as well as a row of them.
- **Members.** `float_member` covers a decimal number written with a dot or with a comma: one to
  three digits after the point, at most three before it, at most five in all (`5.5`, `123,4`,
  `12.345`, `1,234`). `other_member` covers symbols, expressions, slash fractions, functions,
  numbers in other forms, and cells made unreadable: a scribble, a blur no camera could produce, a
  struck-through entry. Nothing of that is written by hand, so the handwritten set has no
  `other_member`.
- **Separators.** `vsep` and `hsep` boxes are padded to 16 px at the detector's 416 px input, which
  is 32 px in the 832 px photographs. In a dense matrix they overlap the boxes of the neighbouring
  cells. That is intended.
- **In the app.** An `other_member` still goes to OCR, with a warning, and that cell is left blank.

## 5. What is in the sets

`train_v0`, the printed set:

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

`handwritten_v0`, the handwritten set:

| Scenes | Count |
|---|---|
| total | 6,000 |
| well-framed matrices | 4,455 |
| misaligned matrices | 693 |
| negatives, with no label | 852 |
| training part / validation part | 5,400 / 600 |

| Class | Boxes | Class | Boxes |
|---|---|---|---|
| `matrix_plain` | 890 | `misaligned_matrix` | 693 |
| `matrix_paren` | 941 | `vsep` | 857 |
| `matrix_bracket` | 862 | `hsep` | 625 |
| `matrix_bars` | 885 | `int_member` | 43,042 |
| `matrix_double_bars` | 877 | `frac_member` | 12,472 |
| | | `float_member` | 5,446 |
| | | `other_member` | 0 |

Facts that a training setup must respect:

- The photographs are 832×832. The detector is planned to run at 416 px, and the separator boxes
  were sized for that.
- Every validation part comes from the same generator as its training part. A good score there
  means "works on images like these", not "works on real pages".
- In `handwritten_v0` the two parts are written with different digits of MNIST. In `train_v0`
  nothing separates them but the scene number.
- A misaligned scene has exactly one box. A negative scene has none, so its label file is empty.
- `other_member` is in the printed set only.
- Every matrix was drawn at random. Nothing is repeated on purpose.
- In `train_v0`, of the 5,805 decimal cells in all scenes, 2,610 have one digit after the point,
  2,020 have two and 1,175 have three. That count includes the cells of misaligned matrices,
  which carry no box of their own, so it is larger than the 5,017 in the table.

What I checked on the finished sets, from their files alone. Printed: every image has its label,
overlay and record; the labels agree with the records and lie inside their images; in a normal
scene no box is nearer than 17 px to the border; all 128 cut-off matrices reach the border; no
separator box is thinner than 31 px; every decimal cell keeps to the limits in section 4. I also
looked at the ten sample sheets, 120 scenes in all, and found nothing wrong. Handwritten: every
page has its image, its label file and its record; every label file has one line per recorded
box; every validation page is written with the test digits of MNIST and every training page with
its training digits. I looked at the nine contact sheets, 46 pages, and at 24 pages of the set,
and found nothing wrong. I did not look at all 6,000 of either set by eye.

## 6. Decisions the user has already made

Do not ask these again. Most are also in the README.

- One detector for all twelve classes, not separate models.
- The framing: one matrix in the central square of a close-up shot. Whole-page photographs are
  not the use case.
- The classes and their rules (section 4), including that a row matrix counts and a bracketed
  comma list does not.
- Decimal numbers are their own class, with the limits above.
- Normal means at most 3° of turn, misaligned starts at 6°. The user also asked that a matrix
  which is misaligned only by its tilt should mostly sit just past that limit: about 30% of them
  lie between 6° and 9°.
- Labels are exact because they come from the typesetter or from the pen. The user needs exact
  borders only around integer and fraction cells: "We don't need precise borders around letters
  or blurry members, only ints and fractions." Decimal cells were added later, and I treat them
  like integers and fractions. Do not spend time on the borders of `other_member`.
- The training data is synthetic. Real handwritten matrices are not in it: the handwritten set is
  made from the digits of MNIST.
- Training runs on this laptop, in WSL.
- The handwritten generator is accepted as it is (2026-12-21, "LGTM"): its pen, its pages, and
  `handwritten_v0` with 6,000 pages, which gives the two sets an equal share. The user was told
  that if handwriting still lags after this training, the answer is more handwritten pages, not
  fewer printed ones.
- The second training runs on both sets together, as one dataset, starting again from the COCO
  weights as the first training did (2026-12-21). The user chose this on my advice over two other
  ways. Fine-tuning the first model on the handwritten set alone would make it forget printed
  matrices, and `other_member` exists only in the printed set. Fine-tuning it on both sets would
  work too, but `tools/train.py` has no option to start from a checkpoint, and I expect about the
  same result, so it was not pursued.

## 7. What is still open: propose, do not assume

Each one comes with my suggestion. None has been tested by training, so treat every suggestion as
a guess to be measured.

1. **How long to train.** The first run of `yolo26n-416` stopped after 88 epochs, by patience 30,
   and took 30 minutes: about 20 seconds an epoch for 5,400 images at 416 px. The merged set has
   10,800 training images, so expect about twice that per epoch: an hour to an hour and a half
   for the same settings, which are 100 epochs at most, patience 30 and batch 32. My suggestion:
   keep the settings of the first run, and change them only if the smoke test says so.
2. **Model size and input size.** Three models were trained on `train_v0`. What the user settled
   on with you then is your record; the first laptop knows only their files. `yolo26n-416`: mAP50
   0.956, 30 minutes. `yolo26s-416`: 0.969, 31 minutes. `yolo26n-832`: 0.974, but 676 seconds an
   epoch, 14.5 hours in all. On the real handwritten crops `yolo26s-416` was worse than
   `yolo26n-416` (section 10). My suggestion: train first the model the phone will use, at 416 px,
   and repeat the others only if the user wants the comparison again.
3. **What the trainer makes of a list of folders.** The merged description gives `train` and `val`
   as lists. Ultralytics accepts them: in its source at the tag `v8.4.232`, read on 2026-12-21,
   `train` and `val` may be a string or a list, every entry of a list is resolved on its own, and
   the labels of an image are found by replacing `images` with `labels` in its path. I could not
   run the trainer on the first laptop, so this is read, not tried. My suggestion: in the smoke
   test, check that the trainer reports 10,800 training images and 1,200 validation images before
   the first epoch. If it reports something else, stop and tell the user.
4. **What to report.** Four things.
   - *On the validation part of each set*, with `tools/evaluate.py`, once per set (section 8, step
     6). It reads one set's folder, so it cannot take the merged description. For the printed set,
     compare with the first model, `yolo26n-416`, judged the same way: precision 0.940, recall
     0.936, mAP50 0.956, mAP50-95 0.856; its weakest classes were `misaligned_matrix` (mAP50
     0.865) and `other_member` (0.913). A fall on the printed set is a real cost of the second
     training: say so. The handwritten set has no earlier score; the new model's is its first.
   - *The trainer's own validation score*, which covers the merged validation part of 1,200
     images. Say that it covers both sets.
   - *On the real handwritten crops*, with `tools/evaluate_handwritten.py`, after the export to
     LiteRT (section 8, step 7). This is the measure that matters, and the first model's numbers
     are the baseline (section 10).
   - *The mistakes that matter in the app*, which `tools/evaluate.py` counts: a well-framed matrix
     taken for misaligned and the reverse, a box in a scene without a matrix, member boxes outside
     their matrix.
5. **If handwriting still lags.** The first model's weakness will not be fixed by more printed
   pages. My suggestion: if the printed score holds and the handwritten crops are still poor, the
   next step is more handwritten pages. The generator makes 6,000 in about 15 minutes with 8
   threads and needs no LaTeX, only MNIST (`python -m tools.handwriting fetch`). It extends an
   existing set when it is called again with `--resume` and a larger `--count`. It needs the
   user's yes, and it can run on either laptop.
6. **The gap between normal and misaligned.** The user once asked whether the gap is needed at
   all. I advised keeping it, because the detector is uncertain right at a threshold, and that
   advice is not confirmed. Where its decision really falls is unknown. `tools/evaluate.py`
   measures it: report how the errors change with the turn of the matrix around 3° and 6°, with
   the fill around 45% and 55%, and with the distance to the frame edge.
7. **Licence.** The Ultralytics documentation says that YOLO26 code and models are under AGPL-3.0
   or the Ultralytics Enterprise licence, and that a closed-source product needs the Enterprise
   licence. Whether the app will be open source is the user's decision. If it was not settled
   during the first training, raise it once, early, before work depends on it.

## 8. Setting up and running on this laptop

What the files of the first run say about the machine. Trust the machine over them.

- WSL 2 with Debian 13; Python 3.12.16 from a standalone build; an NVIDIA GeForce RTX 5070 Laptop
  GPU with driver 596.49; torch 2.15.0 with CUDA 13.2; ultralytics 8.4.232. All of it is written
  down in `requirements-train.txt` and `requirements-export.txt`.
- The repository at `/mnt/c/Users/MSI/src/Matrix-OCR-YOLO26`, and the training set inside the WSL
  filesystem, at `/home/marina/data/train_v0`. Keep the sets there: WSL reads Windows drives
  slowly, and training reads every image many times.
- Training output under `runs/` in the repository, which git ignores.

The steps of this training:

1. `git pull` on `master`.
2. Make sure `handwritten_v0` is at `/home/marina/data/handwritten_v0` and passes the checks in
   section 3.1.
3. Write the description of both sets. It needs nothing beyond Python, so any of the environments
   will do:

       python -m tools.merge_sets --out /home/marina/data/both_v0/dataset.yaml \
           /home/marina/data/train_v0 /home/marina/data/handwritten_v0

   It checks that each set names the classes in their order and has both parts, writes the folders
   as absolute paths, and should print:

       train: 10800 images in 2 folders.
       val: 1200 images in 2 folders.

   It refuses to overwrite an existing file.
4. A smoke test. Read what the trainer says about the set before the first epoch (section 7,
   item 3) and how long an epoch takes:

       python -m tools.train --model yolo26n --data /home/marina/data/both_v0/dataset.yaml --epochs 2 --name smoke-both

5. The real run, once the user has approved the plan:

       python -m tools.train --model yolo26n --data /home/marina/data/both_v0/dataset.yaml --name yolo26n-416-both

   Pass the absolute path of the description, as the first run did.
6. Judge the model on each set. Give the second run another `--out`, or the first report is
   overwritten:

       python -m tools.evaluate --weights runs/yolo26n-416-both/weights/best.pt --data /home/marina/data/train_v0/dataset.yaml --out runs/yolo26n-416-both/evaluation-printed
       python -m tools.evaluate --weights runs/yolo26n-416-both/weights/best.pt --data /home/marina/data/handwritten_v0/dataset.yaml --out runs/yolo26n-416-both/evaluation-handwritten

7. Export to LiteRT in the export environment, as before:

       yolo export format=litert model=runs/yolo26n-416-both/weights/best.pt imgsz=416

   Then judge that file on the real crops, in the same environment, which has `ai-edge-litert`:

       python -m tools.evaluate_handwritten run --model runs/yolo26n-416-both/weights/best.tflite --out runs/yolo26n-416-both/handwritten-crops

   The crops are in `data/handwritten`, which is in git, so they are already here. If the first
   model's `best.tflite` is still on this laptop, run the same command on it into another folder,
   so that both are measured on the same machine.
8. Do not edit a file that is in git to make a path work. The merged description is a new file,
   next to the sets.

## 9. How the user likes to work

- They approve a plan before a long or risky piece of work, and they read explanations: say what
  the problem was and how it was fixed, in plain words.
- Nothing is committed or pushed unless they ask for it. When they ask, say what you committed.
- Before anything is deleted or overwritten, look at it first, as a separate step from the
  deleting.
- They report honestly and expect the same: a failed test, a skipped step or a bad score is stated
  as it is.
- They do not like long detours. Precise boxes matter for integers, fractions and the later
  decimal cells only.
- They judge generated data from contact sheets: show pictures early, and say which of your
  choices they show.
- They asked whether repeated matrices would appear often in the training data. My reading, not
  their words, is that they do not want repeated content in training data.
- On the first laptop, TinyTeX was installed for the user only and `PATH` was left alone. Keep to
  the same spirit here: no system-wide change without asking.

## 10. History worth knowing

- The generator had two defects in its boxes, both fixed before `train_v0` was built. Member boxes
  took in the ink of the row above them; the user saw the fix and said "Looks perfect". A unit
  mistake in the camera step made separator boxes too thick, pushed 2.5% of normal matrices over
  the frame edge and misplaced cut-off ones.
- The user has not yet reviewed the `float_member` class, the printed training set, or the thinner
  separator boxes.
- **The first training**, around 2026-12-11. `yolo26n-416` is the model in use. Every augmentation
  that moves or turns an image was off; the changes of colour and brightness stayed on. Judged by
  `tools/evaluate.py` on the 600 printed validation scenes: precision 0.940, recall 0.936, mAP50
  0.956, mAP50-95 0.856. No well-framed matrix was taken for misaligned; 10 misaligned ones were
  taken for well-framed; 10 had the wrong brackets.
- **That model on real handwriting**, 2026-12-20, with `tools/evaluate_handwritten.py` at
  confidence 0.25, each crop set on a white square with its ink filling 80% of the side. These are
  the numbers the second model has to beat:
  - 166 crops of a lone matrix: a matrix found in 135, called misaligned in 31, missed in none.
    The brackets were right in 128 of the 135.
  - 1,032 cells: the right class in 43%, another class in 27%, no box in 30%. An integer given the
    wrong class was nearly always called `other_member`.
  - `yolo26s-416` was worse on the same crops: 109 found, 55 called misaligned, 2 missed.
  - The crops come from InkML files. They are not photographs and not the app's framing, and
    nearly all their cells are small integers, so they say nothing about fractions and decimals by
    hand. They are in no training set.
- **Why a second generator.** The user's answer to those numbers was a generator of handwritten
  pages, on their spec of eight steps. After the first examples they said most digits "look like
  they were drawn with a sharpie or a really thick pen" and asked for thinner digits and less
  regular brackets. That was done, and they said "Looks good to me".
- **A fault left alone.** The step that fits a matrix to the frame measures it a little off-centre.
  With camera perspective a matrix then fills up to about 3% more of the frame than asked for, and
  under the strong perspective of misaligned scenes it is up to a sixth off. Both sets have it.
  Fixing it would change what the generator reproduces for `train_v0`, so it is written down in
  the README's known issues and nothing was changed.
- I once told the user where the detector's decision between normal and misaligned would fall, got
  it backwards, and corrected it the same day. Nothing is known about where that decision falls;
  only training will show it.

## 11. First message to give the agent

> Read `HANDOFF.md` in this repository completely, then pull `master`. The repository is at
> `<path>`. `train_v0` is at `/home/marina/data/train_v0`, and I am copying `handwritten_v0` next
> to it. Check both sets, write the description of the two with `tools/merge_sets.py`, and give me
> your training plan. Install nothing and start no training until I have seen the plan.

## 12. Where to read more

- The README: its "Classes", "What varies", "Training set", "Handwritten matrices" and "Training
  the detector" sections.
- `tools/merge_sets.py`.
- The contact sheets: `data/generated/corpus_v0/sheets/`, and `handwritten_corpus_v0/sheets/` and
  `handwritten_v0/sheets/` once the user has copied them.
- `summary.txt` and `index.json` of each set.
- Ultralytics documentation and source, read on 2026-12-10 and 2026-12-21:
  https://docs.ultralytics.com/models/yolo26/, https://docs.ultralytics.com/modes/export/, and
  `ultralytics/data/utils.py` at the tag `v8.4.232`, for how a description's folders are read.
