# Robust Facial Expression Recognition Under Partial Face Occlusion Using Deep Learning

Phase 1 implements facial-expression recognition on ordinary, non-occluded face images. Occlusion augmentation, masking, and occlusion-robust architectures are intentionally out of scope for this phase. The code separates data preparation, preprocessing/face detection, model construction, training, evaluation, and the upload application so that an LBP-CNN or another architecture can be added later.

## Dataset

This project uses **FER-2013**, a public dataset of 48×48 grayscale facial-expression images. The images are already face-cropped; face detection is therefore used on uploaded photographs, not to crop the prepared training images. Download the FER-2013 CSV from [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) (Kaggle account/license terms may apply), then provide the downloaded `fer2013.csv` locally. The dataset is not redistributed in this repository.

FER-2013's supplied `Usage` partitions are retained: `Training` is split into training and validation subsets using a fixed, stratified seed; `PublicTest` is reserved for final testing. `PrivateTest` is not used. No test examples enter training or model selection. Prepared arrays and trained artifacts are local and should not be committed.

The class ID mapping follows FER-2013:

| ID | Expression |
|---:|---|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Sad |
| 5 | Surprise |
| 6 | Neutral |

## Setup

Python 3.10–3.12 is supported. A CPU TensorFlow installation is sufficient; GPU use is optional and is reported by TensorFlow at runtime.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Prepare, train, and evaluate

```bash
python -m fer.cli prepare --csv /path/to/fer2013.csv --output data/processed
python -m fer.cli train --data data/processed --artifacts artifacts --epochs 50
```

The default validation fraction is 10% of the original `Training` partition. To tune it, pass `--validation-fraction` to `prepare`. Training saves the best validation-loss checkpoint, history and metric artifacts under `artifacts/`. Test metrics are calculated exactly once after training using the held-out `PublicTest` partition. The report includes accuracy and per-class, macro, and weighted precision, recall, and F1. The confusion matrix and training/validation accuracy and loss plots are also saved.

Run the test suite with `pytest`.

## Image upload application

After training:

```bash
streamlit run app.py
```

Upload a JPG, JPEG, or PNG photograph containing a visible face. OpenCV's bundled Haar cascade detects the largest face; the application reports an actionable error if none is detected. Prediction is limited to the seven FER-2013 expressions and is not a clinical or demographic assessment.

## Project layout

```text
app.py                       Streamlit image-upload interface
src/fer/data.py              FER-2013 CSV validation and leakage-safe partitioning
src/fer/preprocessing.py     Image normalization and face detection/cropping
src/fer/models/              Pluggable Keras model factory and baseline CNN
src/fer/train.py             Training, evaluation, metrics, and artifact output
src/fer/cli.py               Dataset preparation and training command line
tests/                       Focused data and metric tests
docs/                        Dataset, methodology, and limitations
```

## Reproducibility and current status

The repository does not include FER-2013 or pre-trained weights. Training results are only produced by running the commands above on a downloaded dataset; this repository does not claim that training has already run or that a GPU was used. The seeded split and recorded training configuration make runs reproducible, though TensorFlow operations and different hardware may still introduce numerical variation.

See [research notes](docs/research.md) for dataset provenance, methodology, metric definitions, and known limitations.
