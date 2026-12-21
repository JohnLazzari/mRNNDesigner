import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest
from unittest.mock import patch

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QDialog
from mrnntorch.region.input_region import InputRegion
from mrnntorch.region.recurrent_region import RecurrentRegion
from mrnndesigner.app import MainWindow
from mrnndesigner.region_dialog import RegionDialog


class RegionDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def dialog(self, existing=()):
        dialog = RegionDialog(existing)
        self.addCleanup(dialog.close)
        dialog.fields['name'].setText('region_a')
        dialog.fields['num_units'].setText('3')
        return dialog

    def test_recurrent_parameters(self):
        dialog = self.dialog()
        for name, value in dict(sign='neg', base_firing='[1, 2, 3]', init='0.5',
                                parent_region='parent', learnable_bias='true').items():
            dialog.fields[name].setText(value)
        dialog.accept()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        region = dialog.region
        self.assertIsInstance(region, RecurrentRegion)
        self.assertEqual(region.sign, 'neg')
        self.assertEqual(region.parent_region, 'parent')
        self.assertEqual(region.base_firing.tolist(), [1., 2., 3.])
        self.assertTrue(region.base_firing.requires_grad)
        self.assertEqual(region.init.tolist(), [0.5] * 3)

    def test_input_ignores_recurrent_fields(self):
        dialog = self.dialog()
        dialog.region_type.setCurrentText('Input')
        dialog.fields['base_firing'].setText('invalid')
        dialog.accept()
        self.assertIsInstance(dialog.region, InputRegion)
        self.assertNotIn('base_firing', dialog.configuration)

    def test_invalid_entries(self):
        for name, value in [('name', ''), ('num_units', '0'), ('num_units', '1.5'),
                            ('sign', 'other'), ('base_firing', '[1, 2]'),
                            ('init', 'NaN'), ('learnable_bias', 'yes'),
                            ('device', 'not-a-device')]:
            with self.subTest(name=name, value=value):
                dialog = self.dialog()
                dialog.fields[name].setText(value)
                dialog.accept()
                self.assertIsNone(dialog.region)
                self.assertTrue(dialog.error_label.text())

    def test_duplicate_name(self):
        dialog = self.dialog(['region_a'])
        dialog.accept()
        self.assertIsNone(dialog.region)
        self.assertIn('already exists', dialog.error_label.text())

    def test_plus_button_and_cancel(self):
        window = MainWindow()
        self.addCleanup(window.close)
        dialog = self.dialog()
        with patch('mrnndesigner.app.RegionDialog', return_value=dialog):
            QTimer.singleShot(0, dialog.accept)
            window.add_region_button.click()
        self.assertIn('region_a', window.regions)
        self.assertEqual(window.region_list.count(), 1)
        matrix = window.weight_matrix.image.get_array()
        self.assertEqual(matrix.shape, (3, 3))
        self.assertFalse(matrix.any())
        cancelled = self.dialog()
        with patch('mrnndesigner.app.RegionDialog', return_value=cancelled):
            QTimer.singleShot(0, cancelled.reject)
            window.add_region_button.click()
        self.assertEqual(window.region_list.count(), 1)


if __name__ == '__main__':
    unittest.main()
