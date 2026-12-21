import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

if __package__:
    from .backend import NetworkBackend
    from .weight_matrix import WeightMatrixView
    from .connection_dialog import ConnectionDialog
    from .region_dialog import RegionDialog
else:
    from backend import NetworkBackend
    from weight_matrix import WeightMatrixView
    from connection_dialog import ConnectionDialog
    from region_dialog import RegionDialog


# Subclass QMainWindow to customize your application's main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("mRNNDesigner")
        self.resize(1000, 650)
        self.backend = NetworkBackend()
        self.regions = self.backend.regions
        self.region_configurations = self.backend.region_configurations
        self.connection_configurations = self.backend.connection_configurations
        self.connection_source = None

        central_widget = QWidget()
        layout = QVBoxLayout(central_widget)
        self.setCentralWidget(central_widget)

        # Keep the toggle outside the sidebar so it is always accessible.
        self.menu_toggle = QToolButton()
        self.menu_toggle.setArrowType(Qt.ArrowType.LeftArrow)
        self.menu_toggle.setAccessibleName("Collapse side menu")
        self.menu_toggle.setCheckable(True)
        self.menu_toggle.setChecked(True)
        self.menu_toggle.setShortcut("Ctrl+M")
        self.menu_toggle.setToolTip("Collapse side menu (Ctrl+M)")
        self.menu_toggle.toggled.connect(self.toggle_menu)
        layout.addWidget(self.menu_toggle, alignment=Qt.AlignmentFlag.AlignLeft)

        content_layout = QHBoxLayout()
        layout.addLayout(content_layout, stretch=1)

        self.sidebar = QFrame()
        self.sidebar.setFrameShape(QFrame.Shape.StyledPanel)
        self.sidebar.setFixedWidth(220)
        sidebar_layout = QVBoxLayout(self.sidebar)

        region_row = QHBoxLayout()
        region_row.addWidget(QLabel("Add region"))
        self.add_region_button = QToolButton()
        self.add_region_button.setText("+")
        self.add_region_button.setAccessibleName("Add region")
        self.add_region_button.setToolTip("Add region")
        self.add_region_button.clicked.connect(self.add_region)
        region_row.addWidget(self.add_region_button)
        sidebar_layout.addLayout(region_row)
        self.region_list = QListWidget()
        self.region_list.setAccessibleName("Regions")
        sidebar_layout.addWidget(self.region_list)
        content_layout.addWidget(self.sidebar)

        self.connection_sidebar = QFrame()
        self.connection_sidebar.setFrameShape(QFrame.Shape.StyledPanel)
        self.connection_sidebar.setFixedWidth(240)
        connection_layout = QVBoxLayout(self.connection_sidebar)
        connection_header = QHBoxLayout()
        self.connection_heading = QLabel('Connections')
        self.connection_heading.setWordWrap(True)
        connection_header.addWidget(self.connection_heading, stretch=1)
        self.add_connection_button = QToolButton()
        self.add_connection_button.setText('+')
        self.add_connection_button.setAccessibleName('Add connection')
        self.add_connection_button.setToolTip('Add connection from this region')
        self.add_connection_button.clicked.connect(self.add_selected_connection)
        connection_header.addWidget(self.add_connection_button)
        connection_layout.addLayout(connection_header)
        self.connection_list = QListWidget()
        self.connection_list.setAccessibleName('Outgoing connections')
        connection_layout.addWidget(self.connection_list)
        self.connection_empty = QLabel('No outgoing connections. Click + to add one.')
        self.connection_empty.setWordWrap(True)
        connection_layout.addWidget(self.connection_empty)
        content_layout.addWidget(self.connection_sidebar)
        self.connection_sidebar.hide()

        self.weight_matrix = WeightMatrixView()
        content_layout.addWidget(self.weight_matrix, stretch=1)
        self.refresh_weights()

    def refresh_weights(self):
        self.weight_matrix.refresh(*self.backend.weight_matrix())
        self.refresh_connections()

    def show_connections(self, source_name):
        self.connection_source = source_name
        self.refresh_connections()

    def refresh_connections(self):
        self.connection_list.clear()
        if self.connection_source not in self.regions:
            self.connection_source = None
            self.connection_sidebar.hide()
            return
        name = self.connection_source
        self.connection_heading.setText(f'Connections from {name}')
        for destination in self.regions[name].connections:
            item = QListWidgetItem(f'{name} → {destination}')
            item.setData(Qt.ItemDataRole.UserRole, destination)
            self.connection_list.addItem(item)
        self.connection_empty.setVisible(self.connection_list.count() == 0)
        self.connection_sidebar.setVisible(self.menu_toggle.isChecked())

    def add_selected_connection(self):
        if self.connection_source in self.regions:
            self.add_connection(self.connection_source)

    def add_region(self):
        dialog = RegionDialog(self.regions, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.regions[dialog.region_name] = dialog.region
            self.region_configurations[dialog.region_name] = dialog.configuration
            self.add_region_row(dialog.region_name)
            self.refresh_weights()

    def add_region_row(self, name):
        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole, name)
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(4, 4, 4, 4)
        label = QPushButton(name)
        label.setFlat(True)
        label.setStyleSheet('text-align: left;')
        label.setAccessibleName(f'Edit region {name}')
        label.clicked.connect(lambda checked=False: self.edit_region(name))
        label.setMinimumWidth(0)
        label.setToolTip(name)
        layout.addWidget(label, stretch=1)
        button = QToolButton()
        button.setArrowType(Qt.ArrowType.RightArrow)
        button.setAccessibleName(f"Show connections from {name}")
        button.setToolTip(f"Show connections from {name}")
        button.clicked.connect(lambda checked=False: self.show_connections(name))
        layout.addWidget(button)
        item.setSizeHint(row.sizeHint())
        self.region_list.addItem(item)
        self.region_list.setItemWidget(item, row)

    def edit_region(self, name):
        dialog = RegionDialog(
            self.regions, self, configuration=self.region_configurations[name],
            on_save=lambda region, config: self.backend.edit_region(name, region, config))
        if dialog.exec() == QDialog.DialogCode.Accepted:
            if dialog.delete_requested:
                self.backend.delete_region(name)
            elif self.connection_source == name:
                self.connection_source = dialog.region_name
            self.region_list.clear()
            for region_name in self.regions:
                self.add_region_row(region_name)
            self.refresh_weights()

    def add_connection(self, source_name):
        dialog = ConnectionDialog(source_name, self.regions, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            config = dialog.configuration
            self.connection_configurations[(source_name, config['dst_region_name'])] = config
            self.refresh_weights()
            self.statusBar().showMessage(
                f"Added connection: {source_name} → {config['dst_region_name']}", 5000
            )

    def toggle_menu(self, expanded):
        self.sidebar.setVisible(expanded)
        self.connection_sidebar.setVisible(expanded and self.connection_source in self.regions)
        self.menu_toggle.setArrowType(
            Qt.ArrowType.LeftArrow if expanded else Qt.ArrowType.RightArrow
        )
        action = "Collapse side menu" if expanded else "Open side menu"
        self.menu_toggle.setAccessibleName(action)
        self.menu_toggle.setToolTip(f"{action} (Ctrl+M)")


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
