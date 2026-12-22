import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import unittest
from unittest.mock import patch
import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton
from mrnndesigner.app import MainWindow
from mrnndesigner.backend import NetworkBackend, create_region, add_connection
from mrnndesigner.region_dialog import RegionDialog


class RegionEditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.backend = NetworkBackend()
        for name in ('a', 'b'):
            config = dict(name=name, type='Recurrent', num_units=3, sign='pos', device='cpu',
                          base_firing=[1., 2., 3.], init=0.5, parent_region=None, learnable_bias=True)
            self.backend.region_configurations[name] = config
            self.backend.regions[name] = self.make_region(config)
        for src, dst in [('a', 'a'), ('a', 'b'), ('b', 'a'), ('b', 'b')]:
            config = dict(src_region_name=src, dst_region_name=dst, dst_region_units=3, sparsity=None)
            self.backend.connection_configurations[src, dst] = config
            add_connection(self.backend.regions, src, dst, 3)

    def make_region(self, config):
        return create_region(config['type'] == 'Recurrent', **{
            key: value for key, value in config.items() if key not in ('type', 'name')})

    def edit(self, **changes):
        config = dict(self.backend.region_configurations['a'], **changes)
        self.backend.edit_region('a', self.make_region(config), config)

    def test_rename_and_sign_preserve_weights(self):
        before, _ = self.backend.weight_matrix()
        self.edit(name='renamed', sign='neg')
        after, blocks = self.backend.weight_matrix()
        self.assertEqual(list(blocks), ['renamed', 'b'])
        np.testing.assert_array_equal(after[:, :3], -before[:, :3])
        np.testing.assert_array_equal(after[:, 3:], before[:, 3:])
        self.assertIn(('renamed', 'renamed'), self.backend.connection_configurations)
        self.assertIn('renamed', self.backend.regions['b'].connections)

    def test_resize_and_delete(self):
        original = self.backend.regions['b']['b'].parameter.clone()
        self.edit(num_units=2, base_firing=1.)
        matrix, _ = self.backend.weight_matrix()
        self.assertEqual(matrix.shape, (5, 5))
        np.testing.assert_array_equal(self.backend.regions['b']['b'].parameter, original)
        self.backend.delete_region('a')
        self.assertEqual(list(self.backend.regions), ['b'])
        self.assertEqual(list(self.backend.regions['b'].connections), ['b'])
        self.assertEqual(list(self.backend.connection_configurations), [('b', 'b')])
        self.backend.delete_region('b')
        self.assertEqual(self.backend.weight_matrix()[0].shape, (0, 0))

    def test_type_change_removes_incoming_connections(self):
        config = dict(name='a', type='Input', num_units=3, sign='pos', device='cpu')
        self.backend.edit_region('a', self.make_region(config), config)
        self.assertNotIn('a', self.backend.regions['b'].connections)
        self.assertNotIn('a', self.backend.regions['a'].connections)
        self.assertIn('b', self.backend.regions['a'].connections)

    def test_failed_edit_leaves_network_unchanged(self):
        before, _ = self.backend.weight_matrix()
        with patch('mrnndesigner.backend.add_connection', side_effect=RuntimeError('failed')):
            with self.assertRaises(RuntimeError):
                self.edit(num_units=2, base_firing=1.)
        np.testing.assert_array_equal(self.backend.weight_matrix()[0], before)
        self.assertEqual(self.backend.regions['a'].num_units, 3)

    def test_click_prefills_save_cancel_delete(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window.backend = self.backend
        window.regions = self.backend.regions
        window.region_configurations = self.backend.region_configurations
        window.connection_configurations = self.backend.connection_configurations
        window.add_region_row('a')
        window.add_region_row('b')
        window.show_connections('a')
        row = window.region_list.itemWidget(window.region_list.item(0))
        window.show_connections('b')
        with patch('mrnndesigner.app.RegionDialog') as constructor:
            QTest.mouseClick(row.findChild(QPushButton), Qt.MouseButton.LeftButton)
            constructor.assert_not_called()
        self.assertEqual(window.connection_source, 'a')
        self.assertFalse(window.connection_sidebar.isHidden())
        def save():
            dialog = QApplication.activeModalWidget()
            self.assertEqual(dialog.fields['base_firing'].text(), '[1.0, 2.0, 3.0]')
            self.assertEqual(dialog.fields['learnable_bias'].text(), 'true')
            self.assertEqual(dialog.fields['init'].text(), '0.5')
            dialog.fields['name'].setText('renamed')
            dialog.accept()
        QTimer.singleShot(0, save)
        QTest.mouseDClick(row.findChild(QPushButton), Qt.MouseButton.LeftButton)
        self.assertIn('renamed', window.regions)
        self.assertEqual(window.connection_source, 'renamed')
        self.assertEqual(window.connection_list.item(0).text(), 'renamed → renamed')
        QTimer.singleShot(0, lambda: QApplication.activeModalWidget().reject())
        window.edit_region('renamed')
        self.assertIn('renamed', window.regions)
        QTimer.singleShot(0, lambda: QApplication.activeModalWidget().delete_button.click())
        window.edit_region('renamed')
        self.assertNotIn('renamed', window.regions)
        self.assertTrue(window.connection_sidebar.isHidden())
        self.assertEqual(window.region_list.count(), 1)
        self.assertEqual(window.weight_matrix.image.get_array().shape, (3, 3))
