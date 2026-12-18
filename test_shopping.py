import unittest

from shopping import evaluate, load_data, train_model


class TestShopping(unittest.TestCase):
    def test_load_data(self):
        evidence, labels = load_data("shopping.csv")
        self.assertEqual(len(evidence), len(labels))
        self.assertGreater(len(evidence), 12000)
        self.assertEqual(len(evidence[0]), 17)
        self.assertEqual(
            evidence[0],
            [0, 0.0, 0, 0.0, 1, 0.0, 0.2, 0.2, 0.0, 0.0,
             1, 1, 1, 1, 1, 1, 0]
        )
        self.assertEqual(labels[0], 0)

    def test_evaluate(self):
        labels = [1, 1, 0, 0, 1, 0]
        predictions = [1, 0, 0, 0, 1, 1]
        sensitivity, specificity = evaluate(labels, predictions)
        self.assertAlmostEqual(sensitivity, 2 / 3)
        self.assertAlmostEqual(specificity, 2 / 3)

    def test_train_model(self):
        evidence = [[0, 0.0], [1, 1.0], [2, 2.0], [3, 3.0]]
        labels = [0, 0, 1, 1]
        model = train_model(evidence, labels)
        self.assertEqual(model.predict([[2.5, 2.5]])[0], 1)


if __name__ == "__main__":
    unittest.main()