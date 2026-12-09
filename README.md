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

Generated datasets, training output and model files are not committed. See `.gitignore`.
