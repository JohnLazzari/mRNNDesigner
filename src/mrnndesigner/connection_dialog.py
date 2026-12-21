"""Create outgoing connections through mRNNTorch's region API."""

import math

from mrnntorch.region.recurrent_region import RecurrentRegion
from mrnntorch.region.region_base import DEFAULT_CONNECTIONS
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFormLayout,
    QLabel, QLineEdit, QVBoxLayout,
)

if __package__:
    from .backend import add_connection
else:
    from backend import add_connection


class ConnectionDialog(QDialog):
    def __init__(self, source_name, regions, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Add connection from {source_name}")
        self.setMinimumWidth(440)
        self.source_name = source_name
        self.regions = regions
        self.configuration = None
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        form.addRow("Source region", QLabel(source_name))
        self.destination = QComboBox()
        self.destination.setAccessibleName("Destination region")
        # mRNNTorch supports input -> recurrent and recurrent -> recurrent.
        self.destination.addItems([
            name for name, region in regions.items()
            if isinstance(region, RecurrentRegion)
        ])
        form.addRow("Destination region", self.destination)
        self.sparsity = QLineEdit()
        default = DEFAULT_CONNECTIONS['sparsity']
        if default is not None:
            self.sparsity.setText(str(default))
        self.sparsity.setPlaceholderText("Blank or None for dense; otherwise 0–1")
        form.addRow("Sparsity", self.sparsity)
        note = QLabel(
            "Connections target recurrent regions, including the source itself if it is "
            "recurrent. Sparsity is the fraction of weights masked to zero "
            "(0 = dense, 1 = all zero)."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        self.error_label = QLabel()
        self.error_label.setWordWrap(True)
        layout.addWidget(self.error_label)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Add connection")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        if not self.destination.count():
            self.error_label.setText("Add a recurrent region first to use as a destination.")
            self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)

    def accept(self):
        try:
            destination_name = self.destination.currentText()
            destination = self.regions.get(destination_name)
            if not isinstance(destination, RecurrentRegion):
                raise ValueError("Select a recurrent destination region.")
            source = self.regions[self.source_name]
            if source.has_connection_to(destination_name):
                raise ValueError("This connection already exists.")
            text = self.sparsity.text().strip()
            sparsity = None
            if text and text.lower() != "none":
                try:
                    sparsity = float(text)
                except ValueError as error:
                    raise ValueError("Sparsity must be a number from 0 to 1, or blank.") from error
                if not math.isfinite(sparsity) or not 0 <= sparsity <= 1:
                    raise ValueError("Sparsity must be between 0 and 1.")
            kwargs = dict(
                dst_region_name=destination_name,
                dst_region_units=destination.num_units,
                sparsity=sparsity,
            )
            add_connection(self.regions, self.source_name, **kwargs)
        except Exception as error:
            self.error_label.setText(f"Could not add connection: {error}")
            return
        self.configuration = {"src_region_name": self.source_name, **kwargs}
        super().accept()
