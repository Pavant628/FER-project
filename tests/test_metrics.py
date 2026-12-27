import numpy as np

from fer.train import calculate_metrics


def test_metrics_include_per_class_macro_weighted_and_confusion_matrix():
    truth = np.arange(7)
    predicted = np.arange(7)
    metrics = calculate_metrics(truth, predicted)
    assert metrics["accuracy"] == 1.0
    assert metrics["f1_macro"] == 1.0
    assert metrics["f1_weighted"] == 1.0
    assert metrics["per_class"]["Happy"]["support"] == 1
    assert np.asarray(metrics["confusion_matrix"]).shape == (7, 7)
    assert metrics["classification_report"]["macro avg"]["f1-score"] == 1.0
