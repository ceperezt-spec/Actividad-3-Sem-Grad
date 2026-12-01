import pytest
from pydantic import ValidationError
from app import IrisInput, CONTRACT

VALID = CONTRACT["examples"]["valid_input"]


def test_valid_example_accepted():
    assert IrisInput(**VALID).sepal_length_cm == 5.1


def test_invalid_example_rejected():
    with pytest.raises(ValidationError):
        IrisInput(**CONTRACT["examples"]["invalid_input"])


@pytest.mark.parametrize("field,bad", [
    ("sepal_width_cm", None), ("petal_length_cm", 99.0), ("petal_width_cm", -0.1),
    ("sepal_length_cm", "5.1"), ("sepal_length_cm", True), ("sepal_length_cm", float("nan")),
])
def test_bad_values_rejected(field, bad):
    with pytest.raises(ValidationError):
        IrisInput(**{**VALID, field: bad})


def test_extra_and_missing_fields_rejected():
    with pytest.raises(ValidationError):
        IrisInput(**{**VALID, "color": "azul"})
    with pytest.raises(ValidationError):
        IrisInput(sepal_length_cm=5.1)


def test_integers_accepted_as_float():
    assert IrisInput(sepal_length_cm=6, sepal_width_cm=3, petal_length_cm=4, petal_width_cm=1).petal_width_cm == 1
