import unittest

import pandas as pd

from utils import prepare_features


class PrepareFeaturesTests(unittest.TestCase):
    def test_prepare_features_handles_lowercase_dataset_columns(self):
        df = pd.DataFrame(
            [
                {
                    'survived': 1,
                    'pclass': 1,
                    'sex': 'female',
                    'age': 34.0,
                    'sibsp': 0,
                    'parch': 0,
                    'fare': 35.5,
                    'embarked': 'S',
                    'name': 'Doe, Mrs. John',
                    'cabin': 'C85',
                }
            ]
        )

        features = prepare_features(df)

        self.assertEqual(features.shape[1], 12)
        self.assertIn('Pclass', features.columns)
        self.assertIn('Sex', features.columns)
        self.assertIn('Age', features.columns)


if __name__ == '__main__':
    unittest.main()
