"""Padding of numeric series must not change a patient's prediction.

The embedding of numeric inputs has a bias, so the padded steps of a shorter
patient became nonzero vectors that the models read as data.
"""

import unittest
import warnings

import torch

from pyhealth import models
from pyhealth.datasets import create_sample_dataset
from pyhealth.datasets.utils import collate_fn_dict_with_padding
from pyhealth.interpret.methods import IntegratedGradients
from pyhealth.models.utils import get_series_mask

# The first step is a real one without measurements.
SHORT = [[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]]
LONG = [[2.0, 1.0], [1.0, 1.0], [4.0, 2.0], [1.0, 3.0], [2.0, 2.0]]
MODELS = ["RNN", "Transformer", "StageNet", "StageAttentionNet"]


def with_times(steps):
    return [float(i) for i in range(len(steps))], steps


def make_dataset(*series):
    samples = [
        {"patient_id": f"p{i}", "labs": value, "label": i % 2}
        for i, value in enumerate(series)
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return create_sample_dataset(
            samples, {"labs": "nested_sequence_floats"}, {"label": "binary"},
            dataset_name="numeric_padding",
        )


class TestNumericPadding(unittest.TestCase):
    def test_prediction_does_not_depend_on_the_batch(self):
        inputs = {
            "nested_sequence_floats": (SHORT, LONG),
            "stagenet_tensor": (with_times(SHORT), with_times(LONG)),
        }
        for schema, values in inputs.items():
            samples = [
                {"patient_id": f"p{i}", "labs": value, "label": i}
                for i, value in enumerate(values)
            ]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dataset = create_sample_dataset(
                    samples, {"labs": schema}, {"label": "binary"},
                    dataset_name="numeric_padding",
                )
                alone = collate_fn_dict_with_padding([dataset[0]])
                batch = collate_fn_dict_with_padding([dataset[0], dataset[1]])
                for name in MODELS:
                    with self.subTest(schema=schema, model=name):
                        torch.manual_seed(0)
                        model = getattr(models, name)(dataset=dataset).eval()
                        with torch.no_grad():
                            expected = model(**alone)["y_prob"][0]
                            actual = model(**batch)["y_prob"][0]
                        torch.testing.assert_close(actual, expected)

    def test_only_trailing_zero_steps_are_padding(self):
        x = torch.tensor([[[0.0], [2.0], [0.0], [1.0], [0.0]], [[0.0]] * 5])
        expected = [[True, True, True, True, False], [True] + [False] * 4]
        self.assertEqual(get_series_mask(x).tolist(), expected)

    def test_a_leading_zero_step_is_read(self):
        dataset = make_dataset(SHORT, SHORT[1:])
        full, cut = (collate_fn_dict_with_padding([dataset[i]]) for i in (0, 1))
        for name in MODELS:
            with self.subTest(model=name), torch.no_grad():
                torch.manual_seed(0)
                model = getattr(models, name)(dataset=dataset).eval()
                difference = model(**full)["logit"] - model(**cut)["logit"]
                self.assertGreater(difference.abs().item(), 1e-5)

    def test_transformer_truncates_the_mask_with_the_series(self):
        dataset = make_dataset(SHORT, LONG, SHORT[:2], LONG[:2])
        model = models.Transformer(dataset=dataset, max_seq_len=2).eval()
        batch = collate_fn_dict_with_padding([dataset[0], dataset[1]])
        cut = collate_fn_dict_with_padding([dataset[2], dataset[3]])
        with torch.no_grad():
            torch.testing.assert_close(model(**batch)["logit"], model(**cut)["logit"])
        IntegratedGradients(model, use_embeddings=True).attribute(**batch, steps=2)

    def test_relevance_is_read_at_the_last_step(self):
        dataset = make_dataset(SHORT, LONG)
        batch = collate_fn_dict_with_padding([dataset[0], dataset[1]])
        model = models.StageAttentionNet(dataset=dataset)
        relevance = {"labs": torch.eye(len(LONG)).repeat(2, 1, 1)}
        rows = model.get_relevance_tensor(relevance, **batch)["labs"]
        self.assertEqual(rows.argmax(dim=1).tolist(), [2, 4])

    def test_attributions_do_not_depend_on_the_batch(self):
        dataset = make_dataset(SHORT, LONG)
        alone = collate_fn_dict_with_padding([dataset[0]])
        batch = collate_fn_dict_with_padding([dataset[0], dataset[1]])
        for name in MODELS[1:]:
            with self.subTest(model=name):
                torch.manual_seed(0)
                model = getattr(models, name)(dataset=dataset).eval()
                method = IntegratedGradients(model, use_embeddings=True)
                expected, actual = (
                    method.attribute(
                        **data, steps=5, target_class_idx=0,
                        baseline={"labs": torch.zeros_like(data["labs"])},
                    )["labs"][0]
                    for data in (alone, batch)
                )
                torch.testing.assert_close(actual[: len(SHORT)], expected)
                self.assertEqual(actual[len(SHORT):].abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
