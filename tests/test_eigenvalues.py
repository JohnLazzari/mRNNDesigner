import os
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import torch
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from mrnndesigner.app import MainWindow
from mrnndesigner.backend import add_connection, create_region
from mrnndesigner.eigenvalues import EigenvalueView


class EigenvalueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_signed_network_and_region_filter(self):
        window = MainWindow()
        self.addCleanup(window.close)
        for name, recurrent, sign in [('exc', True, 'pos'), ('inh', True, 'neg'), ('input', False, 'pos')]:
            window.regions[name] = create_region(recurrent, num_units=1, sign=sign, device='cpu')
        for src, dst, weight in [('exc', 'inh', 2), ('inh', 'exc', 2), ('input', 'exc', 5)]:
            add_connection(window.regions, src, dst, 1)
            with torch.no_grad():
                window.regions[src].connections[dst].parameter.fill_(weight)
        window.refresh_weights()
        view = window.eigenvalue_view
        self.assertTrue(all(box.isChecked() for box in view.checkboxes.values()))
        np.testing.assert_allclose(np.sort_complex(view.eigenvalues), [0-2j, 0, 0+2j], atol=1e-6)
        self.assertGreater(view.figure.axes[0].get_ylim()[1], 2)
        view.checkboxes['input'].setChecked(False)
        np.testing.assert_allclose(np.sort_complex(view.eigenvalues), [0-2j, 0+2j], atol=1e-6)
        view.checkboxes['inh'].setChecked(False)
        np.testing.assert_array_equal(view.eigenvalues, [0])
        self.assertEqual(window.weight_matrix.image.get_array().shape, (3, 3))
        view.checkboxes['exc'].setChecked(False)
        self.assertEqual(view.eigenvalues.size, 0)
        self.assertEqual(window.plot_splitter.count(), 2)
        self.assertEqual(window.plot_splitter.orientation(), Qt.Orientation.Horizontal)

    def test_selection_survives_refresh_rename_and_growth(self):
        view = EigenvalueView()
        self.addCleanup(view.close)
        view.refresh(np.eye(3), {'a': slice(0, 2), 'b': slice(2, 3)})
        view.checkboxes['a'].setChecked(False)
        np.testing.assert_array_equal(view.eigenvalues, [1])
        view.rename_region('a', 'renamed')
        view.refresh(np.eye(4), {'renamed': slice(0, 2), 'b': slice(2, 3), 'new': slice(3, 4)})
        self.assertFalse(view.checkboxes['renamed'].isChecked())
        self.assertTrue(view.checkboxes['new'].isChecked())
        np.testing.assert_array_equal(view.eigenvalues, [1, 1])
        view.refresh(np.eye(1), {'b': slice(0, 1)})
        self.assertEqual(list(view.checkboxes), ['b'])
        view.refresh(np.empty((0, 0)), {})
        self.assertFalse(view.region_selector.isEnabled())
        self.assertEqual(view.eigenvalues.size, 0)

    def test_unequal_region_sizes_filter_both_axes(self):
        view = EigenvalueView()
        self.addCleanup(view.close)
        matrix = np.array([[1., 2., 9.], [0., 3., 8.], [7., 6., 5.]])
        view.refresh(matrix, {'a': slice(0, 2), 'b': slice(2, 3)})
        view.checkboxes['b'].setChecked(False)
        np.testing.assert_array_equal(np.sort(view.eigenvalues), [1, 3])


if __name__ == '__main__':
    unittest.main()
