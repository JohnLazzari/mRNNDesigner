import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtWidgets import QApplication, QDialog
from mrnntorch.mrnn.config_check import mRNNConfig
from mrnntorch.mrnn.mrnn_base import mRNNBase
from mrnndesigner.app import MainWindow
from mrnndesigner.backend import NetworkBackend, add_connection, create_region


class SaveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.backend = NetworkBackend()
        for name, recurrent in [('input', False), ('exc', True), ('inh', True)]:
            params = dict(num_units=2, sign='neg' if name == 'inh' else 'pos', device='cpu')
            if recurrent:
                params.update(base_firing=0.5, init=0.2, parent_region='cortex', learnable_bias=True)
            self.backend.regions[name] = create_region(recurrent, **params)
            self.backend.region_configurations[name] = dict(
                name=name, type='Recurrent' if recurrent else 'Input', **params)
        for src, dst, sparsity in [('input', 'exc', None), ('exc', 'inh', 0.5), ('inh', 'inh', 0.0)]:
            add_connection(self.backend.regions, src, dst, 2, sparsity)
            self.backend.connection_configurations[src, dst] = dict(
                src_region_name=src, dst_region_name=dst, dst_region_units=2, sparsity=sparsity)

    def test_schema_and_mrnntorch_loading(self):
        contents = self.backend.configuration_json()
        config = mRNNConfig.model_validate_json(contents, strict=True)
        self.assertEqual(config.recurrent_regions[1].sign, 'neg')
        self.assertEqual(config.recurrent_regions[0].base_firing, 0.5)
        self.assertEqual(config.recurrent_regions[0].init, 0.2)
        self.assertEqual(config.recurrent_regions[0].parent_region, 'cortex')
        self.assertTrue(config.recurrent_regions[0].learnable_bias)
        self.assertEqual(config.input_connections[0].src_region, 'input')
        self.assertEqual(config.recurrent_connections[0].sparsity, 0.5)
        self.assertNotIn('type', json.loads(contents)['recurrent_regions'][0])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'network.json'
            path.write_text(contents)
            model = mRNNBase(config=str(path), device='cpu', config_finalize=False)
        self.assertEqual(set(model.region_dict), {'exc', 'inh'})
        self.assertEqual(set(model.inp_dict), {'input'})
        self.assertTrue(model.inp_dict['input'].has_connection_to('exc'))
        self.assertTrue(model.region_dict['exc'].has_connection_to('inh'))
        self.assertTrue(model.region_dict['inh'].has_connection_to('inh'))

    def test_empty_configuration(self):
        self.assertEqual(json.loads(NetworkBackend().configuration_json()), dict(
            recurrent_regions=[], input_regions=[], recurrent_connections=[], input_connections=[]))

    def test_load_round_trip_and_defaults(self):
        contents = self.backend.configuration_json()
        loaded = NetworkBackend()
        loaded.load_configuration_json(contents)
        self.assertEqual(json.loads(loaded.configuration_json()), json.loads(contents))
        self.assertEqual(loaded.region_configurations, self.backend.region_configurations)
        self.assertEqual(loaded.connection_configurations, self.backend.connection_configurations)
        matrix, blocks = loaded.weight_matrix()
        self.assertTrue((matrix[:, blocks['inh']] <= 0).all())
        self.assertTrue((matrix[:, blocks['exc']] >= 0).all())
        loaded.load_configuration_json('{"recurrent_regions": [{"name": "r", "num_units": 2}]}')
        self.assertEqual(list(loaded.regions), ['r'])
        self.assertEqual(loaded.region_configurations['r']['device'], 'cpu')
        self.assertEqual(loaded.region_configurations['r']['init'], 0.0)
        self.assertFalse(loaded.connection_configurations)
        loaded.load_configuration_json('{}')
        self.assertFalse(loaded.regions)

    def test_failed_load_keeps_current_network(self):
        original = self.backend.configuration_json()
        region = self.backend.regions['exc']
        invalid = [
            '{',
            '{"unknown": []}',
            '{"input_regions": [{"name": "i", "num_units": 0}]}',
            '{"recurrent_regions": [{"name": "r", "num_units": 1, "sign": "bad"}]}',
        ]
        data = json.loads(original)
        data['input_regions'].append(data['input_regions'][0])
        invalid.append(json.dumps(data))
        data = json.loads(original)
        data['input_connections'][0]['dst_region'] = 'missing'
        invalid.append(json.dumps(data))
        data = json.loads(original)
        data['recurrent_connections'][0]['src_region'] = 'input'
        invalid.append(json.dumps(data))
        data = json.loads(original)
        data['input_connections'][0]['dst_region'] = 'input'
        invalid.append(json.dumps(data))
        data = json.loads(original)
        data['recurrent_connections'].append(data['recurrent_connections'][0])
        invalid.append(json.dumps(data))
        for contents in invalid:
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                self.backend.load_configuration_json(contents)
            self.assertEqual(self.backend.configuration_json(), original)
            self.assertIs(self.backend.regions['exc'], region)
        with patch('mrnndesigner.backend.create_region', side_effect=RuntimeError('allocation failed')):
            with self.assertRaises(RuntimeError):
                self.backend.load_configuration_json(original)
        self.assertIs(self.backend.regions['exc'], region)

    def test_load_populates_ui_and_handles_cancel_and_errors(self):
        window = MainWindow()
        self.addCleanup(window.close)
        with tempfile.TemporaryDirectory() as directory, \
                patch('mrnndesigner.app.QFileDialog.getOpenFileName') as picker, \
                patch('mrnndesigner.app.QMessageBox.warning') as warning:
            path = Path(directory) / 'network.json'
            path.write_text(self.backend.configuration_json())
            picker.return_value = (str(path), 'JSON files (*.json)')
            window.load_configuration()
            warning.assert_not_called()
            self.assertIs(window.regions, window.backend.regions)
            self.assertEqual(window.region_list.count(), 3)
            self.assertEqual(window.region_configurations, self.backend.region_configurations)
            self.assertEqual(window.connection_configurations, self.backend.connection_configurations)
            self.assertEqual(window.weight_matrix.image.get_array().shape, (6, 6))
            self.assertEqual(window.eigenvalue_view.eigenvalues.size, 6)
            window.show_connections('input')
            self.assertEqual(window.connection_list.item(0).text(), 'input → exc')
            window.eigenvalue_view.checkboxes['exc'].setChecked(False)
            window.load_configuration()
            self.assertTrue(window.eigenvalue_view.checkboxes['exc'].isChecked())
            self.assertIsNone(window.connection_source)
            original = window.backend.configuration_json()
            picker.return_value = ('', '')
            window.load_configuration()
            self.assertEqual(window.backend.configuration_json(), original)
            picker.return_value = (str(path), '')
            path.write_text('invalid')
            window.load_configuration()
            warning.assert_called_once()
            self.assertEqual(window.backend.configuration_json(), original)
            warning.reset_mock()
            path.unlink()
            window.load_configuration()
            warning.assert_called_once()
            self.assertEqual(window.backend.configuration_json(), original)

    def test_rejects_unsupported_values_and_invalid_sparsity(self):
        for field in ('base_firing', 'init'):
            with self.subTest(field=field):
                config = self.backend.region_configurations['exc']
                previous = config[field]
                config[field] = [0.1, 0.2]
                with self.assertRaisesRegex(ValueError, field):
                    self.backend.configuration_json()
                config[field] = previous
        self.backend.connection_configurations['exc', 'inh']['sparsity'] = 1.5
        with self.assertRaises(ValueError):
            self.backend.configuration_json()

    def test_save_cancel_and_write_error(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window.backend = self.backend
        with tempfile.TemporaryDirectory() as directory, \
                patch('mrnndesigner.app.QFileDialog') as dialog_class, \
                patch('mrnndesigner.app.QMessageBox.warning') as warning:
            dialog = dialog_class.return_value
            path = Path(directory) / 'network.json'
            path.write_text('original')
            dialog.selectedFiles.return_value = [str(path)]
            dialog.exec.return_value = QDialog.DialogCode.Rejected
            window.save_configuration()
            self.assertEqual(path.read_text(), 'original')
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            window.save_configuration()
            self.assertEqual(path.read_text(), self.backend.configuration_json())
            warning.assert_not_called()
            self.backend.region_configurations['exc']['init'] = [0.1, 0.2]
            previous = path.read_text()
            window.save_configuration()
            warning.assert_called_once()
            self.assertEqual(path.read_text(), previous)
            self.backend.region_configurations['exc']['init'] = 0.2
            warning.reset_mock()
            dialog.selectedFiles.return_value = [str(Path(directory) / 'missing' / 'network.json')]
            window.save_configuration()
            warning.assert_called_once()


if __name__ == '__main__':
    unittest.main()
