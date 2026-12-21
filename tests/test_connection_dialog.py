import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import unittest
from unittest.mock import patch
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QDialog, QPushButton, QToolButton
from mrnntorch.region.input_region import InputRegion
from mrnntorch.region.recurrent_region import RecurrentRegion
from mrnndesigner.app import MainWindow
from mrnndesigner.connection_dialog import ConnectionDialog


class ConnectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.regions = {
            'a': RecurrentRegion(4, device='cpu'),
            'b': RecurrentRegion(2, device='cpu'),
            'input': InputRegion(3, device='cpu'),
        }

    def dialog(self, source='a'):
        dialog = ConnectionDialog(source, self.regions)
        self.addCleanup(dialog.close)
        return dialog

    def test_self_and_cross_region(self):
        dialog = self.dialog()
        dialog.accept()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertEqual(tuple(self.regions['a']['a'].parameter.shape), (4, 4))
        other = self.dialog()
        other.destination.setCurrentText('b')
        other.accept()
        self.assertEqual(tuple(self.regions['a']['b'].parameter.shape), (2, 4))

    def test_input_targets(self):
        dialog = self.dialog('input')
        self.assertEqual(dialog.destination.count(), 2)
        self.assertEqual(dialog.destination.findText('input'), -1)
        dialog.accept()
        self.assertEqual(tuple(self.regions['input']['a'].parameter.shape), (4, 3))

    def test_sparsity(self):
        for sparsity in ['0', '1', 'None']:
            with self.subTest(sparsity=sparsity):
                self.regions['a'].connections.clear()
                dialog = self.dialog()
                dialog.sparsity.setText(sparsity)
                dialog.accept()
                mask = self.regions['a']['a'].weight_mask
                self.assertEqual(mask.count_nonzero().item(), 0 if sparsity == '1' else 16)
                self.assertFalse(self.regions['a']['a'].zero_connection)

    def test_invalid_and_duplicate(self):
        for value in ['-1', '2', 'nan', 'text']:
            dialog = self.dialog()
            dialog.sparsity.setText(value)
            dialog.accept()
            self.assertFalse(self.regions['a'].connections)
            self.assertTrue(dialog.error_label.text())
        self.dialog().accept()
        original = self.regions['a']['a']
        duplicate = self.dialog()
        duplicate.accept()
        self.assertIn('already exists', duplicate.error_label.text())
        self.assertIs(self.regions['a']['a'], original)

    def test_no_destination_and_cancel(self):
        dialog = ConnectionDialog('input', {'input': self.regions['input']})
        self.addCleanup(dialog.close)
        dialog.accept()
        self.assertIsNone(dialog.configuration)
        cancelled = self.dialog()
        cancelled.reject()
        self.assertFalse(self.regions['a'].connections)

    def test_row_arrow_opens_sidebar_and_plus_opens_dialog(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window.regions.update(self.regions)
        window.add_region_row('a')
        row = window.region_list.itemWidget(window.region_list.item(0))
        self.assertEqual([label.text() for label in row.findChildren(QPushButton)], ['a'])
        dialog = self.dialog()
        with patch('mrnndesigner.app.ConnectionDialog', return_value=dialog) as constructor:
            row.findChild(QToolButton).click()
            constructor.assert_not_called()
            self.assertFalse(window.connection_sidebar.isHidden())
            self.assertEqual(window.connection_source, 'a')
            QTimer.singleShot(0, dialog.accept)
            window.add_connection_button.click()
        constructor.assert_called_once_with('a', self.regions, window)
        self.assertIn(('a', 'a'), window.connection_configurations)
        self.assertEqual(window.connection_list.item(0).text(), 'a → a')
        window.menu_toggle.click()
        self.assertTrue(window.connection_sidebar.isHidden())
        window.menu_toggle.click()
        self.assertFalse(window.connection_sidebar.isHidden())
        window.show_connections('b')
        self.assertEqual(window.connection_list.count(), 0)
        matrix = window.weight_matrix.image.get_array()
        self.assertTrue((matrix[:4, :4] > 0).all())
        self.assertFalse(matrix[4:, :].any())
