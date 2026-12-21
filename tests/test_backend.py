import unittest
import numpy as np

from mrnndesigner.backend import NetworkBackend, add_connection, create_region


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.backend = NetworkBackend()
        self.regions = self.backend.regions

    def test_empty_and_unconnected(self):
        self.assertEqual(self.backend.weight_matrix()[0].shape, (0, 0))
        self.regions['a'] = create_region(True, num_units=3, device='cpu')
        matrix, blocks = self.backend.weight_matrix()
        np.testing.assert_array_equal(matrix, np.zeros((3, 3)))
        self.assertEqual(blocks['a'], slice(0, 3))

    def test_signed_blocks_and_growth_preserve_weights(self):
        self.regions['positive'] = create_region(True, num_units=3, device='cpu')
        self.regions['negative'] = create_region(True, num_units=2, sign='neg', device='cpu')
        add_connection(self.regions, 'positive', 'negative', 2)
        add_connection(self.regions, 'negative', 'positive', 3)
        matrix, _ = self.backend.weight_matrix()
        self.assertTrue((matrix[3:, :3] > 0).all())
        self.assertTrue((matrix[:3, 3:] < 0).all())
        self.assertFalse(matrix[:3, :3].any())
        self.regions['new'] = create_region(True, num_units=1, device='cpu')
        grown, _ = self.backend.weight_matrix()
        np.testing.assert_array_equal(grown[:5, :5], matrix)
        self.assertFalse(grown[5, :].any())
        self.assertFalse(grown[:, 5].any())
        add_connection(self.regions, 'new', 'new', 1)
        final, _ = self.backend.weight_matrix()
        np.testing.assert_array_equal(final[:5, :5], matrix)
        self.assertGreater(final[5, 5], 0)

    def test_input_and_sparse_weights(self):
        self.regions['input'] = create_region(False, num_units=2, sign='neg', device='cpu')
        self.regions['recurrent'] = create_region(True, num_units=4, device='cpu')
        add_connection(self.regions, 'input', 'recurrent', 4, sparsity=0.5)
        matrix, _ = self.backend.weight_matrix()
        block = matrix[2:, :2]
        self.assertEqual(np.count_nonzero(block), 4)
        self.assertTrue((block <= 0).all())
        self.assertFalse(matrix[:2, :].any())
