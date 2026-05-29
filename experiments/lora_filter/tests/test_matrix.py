import unittest

from lora_filter.matrix import cosine_similarity, frobenius_norm, matrix_rank


class MatrixTests(unittest.TestCase):
    def test_matrix_rank_detects_low_rank_update(self):
        matrix = [
            [1.0, 2.0, 3.0],
            [2.0, 4.0, 6.0],
            [3.0, 6.0, 9.0],
        ]

        self.assertEqual(matrix_rank(matrix), 1)

    def test_matrix_rank_detects_full_rank_update(self):
        matrix = [
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
        ]

        self.assertEqual(matrix_rank(matrix), 3)

    def test_vector_metrics_are_stable_for_zero_vectors(self):
        self.assertEqual(frobenius_norm([[3.0, 4.0]]), 5.0)
        self.assertAlmostEqual(cosine_similarity([1.0, 2.0], [2.0, 4.0]), 1.0)
        self.assertEqual(cosine_similarity([0.0, 0.0], [1.0, 0.0]), 0.0)


if __name__ == "__main__":
    unittest.main()
