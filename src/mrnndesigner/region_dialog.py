"""Region creation form using the installed mRNNTorch package."""

import json
import math

from mrnntorch.region.region_base import DEFAULT_REC_REGIONS, DEFAULT_REGION_BASE
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel,
    QLineEdit, QVBoxLayout,
)

if __package__:
    from .backend import create_region
else:
    from backend import create_region


def numeric_value(text, name, num_units):
    """Accept a finite scalar or one value per unit, without executing input."""
    try:
        value = json.loads(text)
    except ValueError as error:
        raise ValueError(f"{name}: enter a number or a JSON list of numbers.") from error
    values = value if isinstance(value, list) else [value]
    if isinstance(value, list) and len(value) != num_units:
        raise ValueError(f"{name}: the list must contain {num_units} values.")
    if any(type(item) not in (int, float) or not math.isfinite(item) for item in values):
        raise ValueError(f"{name}: all values must be finite numbers.")
    # Float tensors also support learnable biases when the user enters integers.
    return [float(item) for item in value] if isinstance(value, list) else float(value)


class RegionDialog(QDialog):
    def __init__(self, existing_names, parent=None, configuration=None, on_save=None):
        super().__init__(parent)
        self.setWindowTitle("Add region")
        self.setMinimumWidth(440)
        self.existing_names = set(existing_names)
        self.on_save = on_save
        self.delete_requested = False
        if configuration is not None:
            self.existing_names.discard(configuration['name'])
            self.setWindowTitle('Edit region')
        self.region = None
        self.region_name = None
        self.configuration = None
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)

        self.region_type = QComboBox()
        self.region_type.addItems(["Recurrent", "Input"])
        form.addRow("Region type", self.region_type)
        self.fields = {}
        for name, label, value, hint in (
            ("name", "Name", "", "Unique region name"),
            ("num_units", "Number of units", "", "Positive integer"),
            ("sign", "Sign", DEFAULT_REGION_BASE["sign"], "pos (excitatory) or neg (inhibitory)"),
            ("device", "Device", "cpu", "cpu, cuda, cuda:0, etc."),
            ("base_firing", "Base firing", str(DEFAULT_REC_REGIONS["base_firing"]), "Number or JSON list with one value per unit"),
            ("init", "Initial value", str(DEFAULT_REC_REGIONS["init"]), "Number or JSON list with one value per unit"),
            ("parent_region", "Parent region", "", "Optional parent label; leave blank for None"),
            ("learnable_bias", "Learnable bias", str(DEFAULT_REC_REGIONS["learnable_bias"]).lower(), "true or false"),
        ):
            field = QLineEdit(value)
            field.setPlaceholderText(hint)
            field.setToolTip(f"{name}: {hint}")
            field.setAccessibleName(label)
            form.addRow(label, field)
            self.fields[name] = field
        self.form = form
        self.region_type.currentTextChanged.connect(self.update_fields)
        note = QLabel("Device defaults to CPU. Base firing and initial value accept a number or a JSON list of values, one per unit.")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.error_label = QLabel()
        self.error_label.setWordWrap(True)
        self.error_label.setAccessibleName("Region validation error")
        layout.addWidget(self.error_label)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Add")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        if configuration is not None:
            self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText('Save')
            self.delete_button = self.buttons.addButton(
                'Delete region', QDialogButtonBox.ButtonRole.DestructiveRole)
            self.delete_button.clicked.connect(self.delete_region)
            for name, field in self.fields.items():
                if name in configuration:
                    value = configuration[name]
                    field.setText('' if value is None else
                                  json.dumps(value) if isinstance(value, (list, bool)) else str(value))
            self.region_type.setCurrentText(configuration['type'])
            self.update_fields(configuration['type'])
            note.setText('Changing the number of units reinitializes connections involving this region. '
                         'Changing to Input removes incoming connections. Deleting removes all connections '
                         'to and from this region.')
        self.fields["name"].setFocus()

    def delete_region(self):
        self.delete_requested = True
        super().accept()

    def update_fields(self, region_type):
        for name in ("base_firing", "init", "parent_region", "learnable_bias"):
            self.form.setRowVisible(self.fields[name], region_type == "Recurrent")
        self.error_label.clear()

    def accept(self):
        try:
            values = {name: field.text().strip() for name, field in self.fields.items()}
            name = values["name"]
            if not name:
                raise ValueError("Enter a region name.")
            if name in self.existing_names:
                raise ValueError("A region with this name already exists.")
            try:
                num_units = int(values["num_units"])
            except ValueError as error:
                raise ValueError("Number of units must be a positive integer.") from error
            if num_units <= 0:
                raise ValueError("Number of units must be a positive integer.")
            if values["sign"] not in ("pos", "neg"):
                raise ValueError("Sign must be pos or neg.")
            if not values["device"]:
                raise ValueError("Enter a device, such as cpu or cuda:0.")
            kwargs = dict(num_units=num_units, sign=values["sign"], device=values["device"])
            recurrent = self.region_type.currentText() == "Recurrent"
            if recurrent:
                if values["learnable_bias"].lower() not in ("true", "false"):
                    raise ValueError("Learnable bias must be true or false.")
                kwargs.update(
                    base_firing=numeric_value(values["base_firing"], "Base firing", num_units),
                    init=numeric_value(values["init"], "Initial value", num_units),
                    parent_region=values["parent_region"] or None,
                    learnable_bias=values["learnable_bias"].lower() == "true",
                )
            region = create_region(recurrent, **kwargs)
            configuration = {"name": name, "type": self.region_type.currentText(), **kwargs}
            if self.on_save is not None:
                self.on_save(region, configuration)
        except Exception as error:
            self.error_label.setText(f"Could not save region: {error}")
            return
        self.region = region
        self.region_name = name
        self.configuration = configuration
        super().accept()
