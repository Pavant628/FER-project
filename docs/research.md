# Phase 1 research notes

## Scope and data source

This phase establishes a baseline for seven-way facial-expression classification on unoccluded FER-2013 face crops. The public dataset contains 48×48 grayscale images and emotion labels. The upstream `Usage` column is treated as provenance, not discarded: `Training` is the only source for both fitting and validation, while `PublicTest` is held out for final evaluation. `PrivateTest` is explicitly excluded. This guards against accidental test leakage and makes the evaluation protocol explicit.

The dataset is not bundled because of its size and upstream distribution terms. Data preparation validates expected columns, labels, partitions, image dimensions, and class presence before saving compressed NumPy split files. The fixed default random seed and stratified validation split are recorded in metadata.

## Processing and model

Prepared face crops are converted to `float32` and scaled from [0, 255] to [0, 1]. The baseline is a Keras CNN with three convolutional blocks, batch normalization, max pooling, dropout, global average pooling, and a seven-class softmax output. The factory in `fer.models` provides the extension point for a future LBP-CNN implementation without changing dataset preparation or evaluation.

The upload application accepts a single photograph, decodes it safely, uses OpenCV's frontal-face Haar cascade, selects the largest detected face, and resizes it to the model's 48×48 input. This simple detector is intended for demonstration and is not a general-purpose face-localization system.

## Evaluation protocol and outputs

Training monitors validation loss, saves the best checkpoint, and applies early stopping. The best-validation checkpoint is restored before predictions are generated on `PublicTest`. No test metric is used for model selection. Outputs include `best_model.keras`, `evaluation.json`, `classification_report.txt`, `confusion_matrix.png`, `training_history.png`, and `training_log.csv`.

Accuracy is the fraction of correct predictions. Precision, recall, and F1 are reported per class plus unweighted macro and support-weighted averages, with zero-division behavior explicitly set to zero. The confusion matrix uses the fixed FER-2013 class order.

## Limitations

FER-2013 is small, class-imbalanced, low-resolution, and collected under varied conditions. A dataset label is not necessarily a reliable measure of a person's internal emotional state. The baseline and Haar face detector may fail on pose, illumination, demographic variation, or image quality. This phase deliberately includes no occlusion-specific training, augmentation, or robustness claim. Results depend on the exact downloaded CSV, runtime, and hardware; no result should be quoted until the documented training and evaluation pipeline has actually run.
