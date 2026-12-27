import numpy as np
import pandas as pd
import pytest

from fer.data import prepare_dataset, load_split


def _fixture_csv(path):
    rows = []
    # Two distinct canonical-source partitions with every class represented.
    for usage, repeat in (("Training", 4), ("PublicTest", 2)):
        for emotion in range(7):
            for sample in range(repeat):
                pixels = np.full(48 * 48, emotion * 20 + sample, dtype=np.uint8)
                rows.append({"emotion": emotion, "pixels": " ".join(map(str, pixels)), "Usage": usage})
    pd.DataFrame(rows).to_csv(path, index=False)
    return rows


def test_prepare_uses_training_only_for_train_and_validation(tmp_path):
    source = tmp_path / "fer2013.csv"
    rows = _fixture_csv(source)
    target = tmp_path / "prepared"
    metadata = prepare_dataset(source, target, validation_fraction=0.25, seed=3)

    train_x, train_y = load_split(target, "train")
    val_x, val_y = load_split(target, "validation")
    test_x, test_y = load_split(target, "test")
    training_values = {int(np.full(48 * 48, row["emotion"] * 20 + sample)[0])
                       for row in rows if row["Usage"] == "Training"
                       for sample in range(4)}
    public_values = {int(np.full(48 * 48, row["emotion"] * 20 + sample)[0])
                     for row in rows if row["Usage"] == "PublicTest"
                     for sample in range(2)}
    assert set(np.unique(train_x)).issubset(training_values)
    assert set(np.unique(val_x)).issubset(training_values)
    assert set(np.unique(test_x)).issubset(public_values)
    assert set(train_y) == set(val_y) == set(test_y) == set(range(7))
    assert metadata["source_partitions"]["test"] == "PublicTest"


def test_prepare_rejects_private_test_partition(tmp_path):
    source = tmp_path / "fer2013.csv"
    _fixture_csv(source)
    frame = pd.read_csv(source)
    frame.loc[0, "Usage"] = "PrivateTest"
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError, match="PrivateTest is intentionally excluded"):
        prepare_dataset(source, tmp_path / "prepared")


def test_prepare_rejects_invalid_validation_fraction(tmp_path):
    with pytest.raises(ValueError, match="validation_fraction"):
        prepare_dataset("unused.csv", tmp_path, validation_fraction=1.0)
