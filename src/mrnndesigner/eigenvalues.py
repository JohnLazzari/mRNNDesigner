"""Eigenvalues of the signed weight matrix restricted to selected regions."""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from PySide6.QtWidgets import (
    QCheckBox, QMenu, QToolButton, QVBoxLayout, QWidget, QWidgetAction,
)


class EigenvalueView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.matrix = np.empty((0, 0))
        self.blocks = {}
        self.checkboxes = {}
        self.eigenvalues = np.array([], dtype=complex)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.region_selector = QToolButton()
        self.region_selector.setAccessibleName('Regions included in eigenvalues')
        self.region_selector.setToolTip('Include connections between checked regions only.')
        self.region_selector.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.region_menu = QMenu(self.region_selector)
        self.region_selector.setMenu(self.region_menu)
        layout.addWidget(self.region_selector)
        self.figure = Figure(layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setAccessibleName('Signed network weight eigenvalues')
        layout.addWidget(self.canvas)

    def rename_region(self, old_name, new_name):
        if old_name in self.checkboxes:
            self.checkboxes[new_name] = self.checkboxes.pop(old_name)

    def refresh(self, matrix, blocks):
        self.matrix = matrix
        self.blocks = blocks
        selected = {name: checkbox.isChecked() for name, checkbox in self.checkboxes.items()}
        self.region_menu.clear()
        self.checkboxes = {}
        for name in blocks:
            checkbox = QCheckBox(name)
            checkbox.setChecked(selected.get(name, True))
            action = QWidgetAction(self.region_menu)
            action.setDefaultWidget(checkbox)
            self.region_menu.addAction(action)
            self.checkboxes[name] = checkbox
            checkbox.toggled.connect(self.plot)
        self.region_selector.setEnabled(bool(blocks))
        self.plot()

    def plot(self):
        names = [name for name, checkbox in self.checkboxes.items() if checkbox.isChecked()]
        self.region_selector.setText(f'Regions ({len(names)}/{len(self.blocks)})')
        indices = [index for name in names
                   for index in range(self.blocks[name].start, self.blocks[name].stop)]
        self.figure.clear()
        axes = self.figure.add_subplot(111)
        axes.add_patch(Circle((0, 0), 1, fill=False, color='#777777', linestyle='--'))
        axes.axhline(0, color='#cccccc', linewidth=0.6)
        axes.axvline(0, color='#cccccc', linewidth=0.6)
        self.eigenvalues = np.array([], dtype=complex)
        message = ''
        if indices:
            try:
                weights = self.matrix[np.ix_(indices, indices)]
                if not np.isfinite(weights).all():
                    raise ValueError('Weights must be finite.')
                self.eigenvalues = np.linalg.eigvals(weights)
            except (ValueError, np.linalg.LinAlgError):
                message = 'Could not calculate eigenvalues for these weights.'
        else:
            message = 'Select a region to view eigenvalues.' if self.blocks else 'Add a region to view eigenvalues.'
        if message:
            axes.text(0.5, 0.95, message, ha='center', va='top', wrap=True,
                      transform=axes.transAxes)
        if self.eigenvalues.size:
            axes.scatter(self.eigenvalues.real, self.eigenvalues.imag, color='#2768b5', s=25)
        radius = max(1.0, float(np.max(np.abs(self.eigenvalues))) if self.eigenvalues.size else 1.0) * 1.15
        axes.set(xlim=(-radius, radius), ylim=(-radius, radius),
                 xlabel='Real', ylabel='Imaginary', title='Weight eigenvalues (Dale’s law)')
        axes.set_aspect('equal', adjustable='box')
        axes.grid(alpha=0.2)
        self.canvas.draw_idle()
