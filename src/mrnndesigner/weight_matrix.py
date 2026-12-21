"""Embedded matrix view; computation and network state live in backend.py."""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget


class WeightMatrixView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setAccessibleName('Network weight matrix')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)
        self.colormap = LinearSegmentedColormap.from_list(
            'weights', ['#c62828', '#ffffff', '#16853b'], N=257
        )
        self.image = None

    def refresh(self, matrix, blocks):
        self.figure.clear()
        axes = self.figure.add_subplot(111)
        self.image = None
        if not matrix.size:
            axes.text(0.5, 0.5, 'Add a region to view network weights.',
                      ha='center', va='center', transform=axes.transAxes)
            axes.set_axis_off()
        else:
            limit = float(np.max(np.abs(matrix))) or 1.0
            self.image = axes.imshow(matrix, cmap=self.colormap, vmin=-limit, vmax=limit,
                                     interpolation='nearest', origin='upper')
            centers = [(block.start + block.stop - 1) / 2 for block in blocks.values()]
            axes.set_xticks(centers, labels=list(blocks), rotation=45, ha='right')
            axes.set_yticks(centers, labels=list(blocks))
            for block in list(blocks.values())[:-1]:
                axes.axhline(block.stop - 0.5, color='#777777', linewidth=0.6)
                axes.axvline(block.stop - 0.5, color='#777777', linewidth=0.6)
            axes.set_xlabel('Source region')
            axes.set_ylabel('Destination region')
            axes.set_title('Network weights')
            self.figure.colorbar(self.image, ax=axes, label='Weight')
        self.canvas.draw_idle()
