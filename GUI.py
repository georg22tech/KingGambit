import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
try:
    import optuna
except ImportError:
    optuna = None
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QIcon
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QStackedWidget,
)
from bridge_client import MT5BridgeClient

class GuiSignals(QObject):
    status_changed = Signal(str)
    error_dialog = Signal(str, str)
    info_dialog = Signal(str, str)
    append_text = Signal(object, str)
    training_button_enabled = Signal(bool)
    dataset_label_changed = Signal(str)
    model_label_changed = Signal(str)
    dialog_finished = Signal(object, bool)
    bridge_datasets_loaded = Signal(object, object, str)


class Gui(QMainWindow):
    def __init__(self, agent_class):
        super().__init__()
        self.agent_class = agent_class
        self.feature_profiles = self.agent_class.get_feature_profiles()

        self.agent_instance = None
        self.loaded_data = None
        self.loaded_model_path = None
        self.training_thread = None
        self.population_configs = []
        self.current_hidden_layers = [256, 128, 64]
        self.current_test_settings = {
            "start_cash": 1000.0,
            "position_size": 0.1,
        }
        self.current_gene_settings = {
            "w_unrealized": {"min": 0.1, "max": 5.0},
            "w_realized": {"min": 10.0, "max": 200.0},
            "w_invalid": {"min": 0.0001, "max": 0.01},
            "w_idle": {"min": 0.0, "max": 0.005},
        }
        self.optuna_settings = {
            "trials": 12,
            "lr_min": 0.0001,
            "lr_max": 0.01,
            "gamma_min": 0.80,
            "gamma_max": 0.999,
            "epochs_min": 5,
            "epochs_max": 25,
            "cash_min": 500.0,
            "cash_max": 2500.0,
            "position_size_min": 0.01,
            "position_size_max": 0.25,
            "layer_count_min": 1,
            "layer_count_max": 4,
            "layer_width_min": 32,
            "layer_width_max": 512,
        }
        self.best_optuna_result = None

        self.is_evolving = False
        self.pop_size = 0
        self.target_epochs = 0
        self.pop_profits = []
        self.pop_rewards = []
        self.profit_lines = []
        self.reward_lines = []
        self.reward_mean_line = None
        self.profit_mean_line = None
        self.reward_std_band = None
        self.profit_std_band = None
        self.allowed_profiles = list(self.feature_profiles)
        self.random_seed = 42
        self.history_lock = threading.Lock()
        self.bridge_client = None
        self.bridge_settings_path = Path.home() / ".config" / "kinggambit" / "bridge.json"

        self.signals = GuiSignals()
        self.signals.status_changed.connect(self._set_status)
        self.signals.error_dialog.connect(self._show_error)
        self.signals.info_dialog.connect(self._show_info)
        self.signals.append_text.connect(self._append_text)
        self.signals.training_button_enabled.connect(self._set_training_enabled)
        self.signals.dataset_label_changed.connect(self.dataset_label.setText if hasattr(self, "dataset_label") else lambda _: None)
        self.signals.model_label_changed.connect(self.model_label.setText if hasattr(self, "model_label") else lambda _: None)
        self.signals.dialog_finished.connect(self._finish_dialog)
        self.signals.bridge_datasets_loaded.connect(self._finish_bridge_load)

        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(500)
        self.poll_timer.timeout.connect(self._poll_ui_updates)

        self.setWindowTitle("KingGambit RL - Qt Evolution Studio")
        self.resize(1440, 900)
        self.setMinimumSize(1024, 700)
        icon_path = os.path.join(os.path.dirname(__file__), "KG.ico")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        self._create_widgets()
        self._connect_signals()
        self._apply_stylesheet()

    def _connect_signals(self):
        self.signals.dataset_label_changed.disconnect()
        self.signals.dataset_label_changed.connect(self.dataset_label.setText)
        self.signals.model_label_changed.disconnect()
        self.signals.model_label_changed.connect(self.model_label.setText)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self._on_mode_changed(self.mode_combo.currentIndex())

    def _apply_stylesheet(self):
        self.setStyleSheet(
            """
            QMainWindow {
                background: #09111f;
            }
            QWidget {
                color: #e5eef8;
                font-family: "DejaVu Sans";
                font-size: 11pt;
            }
            QFrame#card, QGroupBox {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #102037, stop:1 #0c182b);
                border: 1px solid #233958;
                border-radius: 16px;
            }
            QGroupBox {
                font-weight: 700;
                margin-top: 14px;
                padding-top: 14px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 14px;
                padding: 3px 8px;
                color: #000000;
                background: #c9ecff;
                border-radius: 6px;
            }
            QLabel#title {
                font-size: 24pt;
                font-weight: 800;
                color: #f6fbff;
            }
            QLabel#subtitle {
                color: #000000;
                background: #dcecf7;
                border-radius: 7px;
                padding: 5px 7px;
                font-size: 11pt;
            }
            QLabel#statusPill {
                background: #d8f1ff;
                border: 1px solid #6c91ad;
                border-radius: 12px;
                padding: 8px 12px;
                color: #000000;
                font-weight: 600;
            }
            QLineEdit, QTextEdit, QComboBox, QListWidget {
                background: #ffffff;
                color: #000000;
                border: 1px solid #6c829b;
                border-radius: 10px;
                padding: 8px 10px;
                selection-background-color: #3aa3ff;
                selection-color: #000000;
            }
            QLineEdit::placeholder {
                color: #3d4650;
            }
            QComboBox QAbstractItemView {
                background: #ffffff;
                color: #000000;
                selection-background-color: #b9e3ff;
                selection-color: #000000;
            }
            QPushButton {
                background: #1b7fff;
                border: none;
                border-radius: 12px;
                padding: 10px 14px;
                font-weight: 700;
                color: white;
            }
            QPushButton:hover {
                background: #3190ff;
            }
            QPushButton:disabled {
                background: #33465f;
                color: #a0afc2;
            }
            QPushButton#secondary {
                background: #132742;
                border: 1px solid #2b4d78;
            }
            QPushButton#secondary:hover {
                background: #183252;
            }
            QProgressBar {
                background: #08111f;
                border: 1px solid #28405f;
                border-radius: 10px;
                text-align: center;
                min-height: 22px;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #15c3ff, stop:1 #1b7fff);
                border-radius: 9px;
            }
            QScrollArea {
                border: none;
            }
            QCheckBox {
                spacing: 10px;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
            }
            """
        )

    def _create_widgets(self):
        central = QWidget()
        self.setCentralWidget(central)

        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(16, 16, 16, 16)
        root_layout.setSpacing(16)

        left_panel = self._build_left_panel()
        right_panel = self._build_right_panel()

        root_layout.addWidget(left_panel, 0)
        root_layout.addWidget(right_panel, 1)

    def _build_left_panel(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(360)
        scroll.setMaximumWidth(430)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setSpacing(14)
        layout.setContentsMargins(0, 0, 0, 0)

        hero = QFrame()
        hero.setObjectName("card")
        hero_layout = QVBoxLayout(hero)
        hero_layout.setSpacing(8)

        title = QLabel("KingGambit Evolution Lab")
        title.setObjectName("title")
        subtitle = QLabel("Qt-styled control room for multi-profile RL trading experiments.")
        subtitle.setObjectName("subtitle")
        subtitle.setWordWrap(True)
        hero_layout.addWidget(title)
        hero_layout.addWidget(subtitle)

        self.status_label = QLabel("Status: Ready")
        self.status_label.setObjectName("statusPill")
        self.status_label.setWordWrap(True)
        hero_layout.addWidget(self.status_label)
        layout.addWidget(hero)

        layout.addWidget(self._create_load_group())
        layout.addWidget(self._create_train_group())
        layout.addWidget(self._create_progress_group())
        layout.addWidget(self._create_test_group())
        layout.addStretch(1)

        scroll.setWidget(container)
        return scroll

    def _build_right_panel(self):
        panel = QFrame()
        panel.setObjectName("card")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        header = QLabel("Population Telemetry")
        header.setFont(QFont("DejaVu Sans", 16, QFont.Weight.Bold))
        layout.addWidget(header)

        self.fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        self.ax1, self.ax2 = axes.flatten()
        self.fig.tight_layout(pad=3.0)
        self._configure_axes()

        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setObjectName("secondary")
        self.toolbar.setStyleSheet("QToolBar { background: transparent; border: none; }")

        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)
        return panel

    def _create_load_group(self):
        group = QGroupBox("1. Load Data & Model")
        layout = QVBoxLayout(group)
        layout.setSpacing(10)

        self.dataset_label = QLabel("Dataset: None")
        self.model_label = QLabel("Model: New (untrained)")
        self.dataset_label.setWordWrap(True)
        self.model_label.setWordWrap(True)

        load_csv_btn = QPushButton("Load Dataset (.csv)")
        load_csv_btn.clicked.connect(self._load_dataset_action)
        load_bridge_btn = QPushButton("Connect MT5 Bridge")
        load_bridge_btn.setObjectName("secondary")
        load_bridge_btn.clicked.connect(self._load_bridge_dataset_action)
        load_mt5_btn = QPushButton("Direct MT5 (Windows)")
        load_mt5_btn.setObjectName("secondary")
        load_mt5_btn.clicked.connect(self._load_mt5_dataset_action)
        if mt5 is None:
            load_mt5_btn.setEnabled(False)
            load_mt5_btn.setToolTip("Use the MT5 Bridge when running on Raspberry Pi.")
        load_model_btn = QPushButton("Load Trained Model (.pth)")
        load_model_btn.setObjectName("secondary")
        load_model_btn.clicked.connect(self._load_model_action)

        layout.addWidget(self.dataset_label)
        layout.addWidget(self.model_label)
        layout.addWidget(load_csv_btn)
        layout.addWidget(load_bridge_btn)
        layout.addWidget(load_mt5_btn)
        layout.addWidget(load_model_btn)
        return group

    def _create_train_group(self):
        group = QGroupBox("2. Genetic Training")
        outer = QVBoxLayout(group)
        outer.setSpacing(12)

        mode_row = QHBoxLayout()
        mode_label = QLabel("Tuning Mode")
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Manual Evolution", "Optuna Tuning"])
        mode_row.addWidget(mode_label)
        mode_row.addWidget(self.mode_combo, 1)
        outer.addLayout(mode_row)

        self.mode_stack = QStackedWidget()

        manual_page = QWidget()
        manual_layout = QVBoxLayout(manual_page)
        manual_layout.setContentsMargins(0, 0, 0, 0)
        manual_layout.setSpacing(12)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft)
        form.setFormAlignment(Qt.AlignTop)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(10)

        self.pop_entry = self._make_line_edit("10")
        self.gen_entry = self._make_line_edit("5")
        self.epochs_entry = self._make_line_edit("20")
        self.cash_entry = self._make_line_edit("1000")
        self.lr_entry = self._make_line_edit("0.001")
        self.gamma_entry = self._make_line_edit("0.9")
        self.hidden_layers_entry = self._make_line_edit("256,128,64")

        form.addRow("Population Size", self.pop_entry)
        form.addRow("Generations", self.gen_entry)
        form.addRow("Epochs per Agent", self.epochs_entry)
        form.addRow("Seed Cash ($)", self.cash_entry)
        form.addRow("Learning Rate", self.lr_entry)
        form.addRow("Gamma", self.gamma_entry)
        form.addRow("Hidden Layers", self.hidden_layers_entry)
        manual_layout.addLayout(form)

        self.allow_stacking_checkbox = QCheckBox("Allow stacking")
        self.allow_stacking_checkbox.setChecked(False)
        self.save_model_checkbox = QCheckBox("Save best model after evolution")
        self.save_model_checkbox.setChecked(True)
        manual_layout.addWidget(self.allow_stacking_checkbox)
        manual_layout.addWidget(self.save_model_checkbox)

        gene_group = QGroupBox("Gene Ranges")
        gene_layout = QGridLayout(gene_group)
        gene_layout.setHorizontalSpacing(10)
        gene_layout.setVerticalSpacing(8)
        gene_layout.addWidget(QLabel("Gene"), 0, 0)
        gene_layout.addWidget(QLabel("Min"), 0, 1)
        gene_layout.addWidget(QLabel("Max"), 0, 2)

        self.gene_entries = {}
        for row_idx, (gene_name, bounds) in enumerate(self.current_gene_settings.items(), start=1):
            gene_layout.addWidget(QLabel(gene_name), row_idx, 0)
            min_entry = self._make_line_edit(str(bounds["min"]))
            max_entry = self._make_line_edit(str(bounds["max"]))
            self.gene_entries[gene_name] = {"min": min_entry, "max": max_entry}
            gene_layout.addWidget(min_entry, row_idx, 1)
            gene_layout.addWidget(max_entry, row_idx, 2)
        manual_layout.addWidget(gene_group)

        self.mode_stack.addWidget(manual_page)

        optuna_page = QWidget()
        optuna_layout = QVBoxLayout(optuna_page)
        optuna_layout.setContentsMargins(0, 0, 0, 0)
        optuna_layout.setSpacing(12)

        optuna_hint = QLabel("Optuna samples model, test, and gene parameters per trial and keeps the best result.")
        optuna_hint.setWordWrap(True)
        optuna_hint.setObjectName("subtitle")
        optuna_layout.addWidget(optuna_hint)

        optuna_form = QFormLayout()
        optuna_form.setLabelAlignment(Qt.AlignLeft)
        optuna_form.setHorizontalSpacing(14)
        optuna_form.setVerticalSpacing(10)
        self.optuna_trials_entry = self._make_line_edit(str(self.optuna_settings["trials"]))
        self.optuna_epochs_min_entry = self._make_line_edit(str(self.optuna_settings["epochs_min"]))
        self.optuna_epochs_max_entry = self._make_line_edit(str(self.optuna_settings["epochs_max"]))
        self.optuna_lr_min_entry = self._make_line_edit(str(self.optuna_settings["lr_min"]))
        self.optuna_lr_max_entry = self._make_line_edit(str(self.optuna_settings["lr_max"]))
        self.optuna_gamma_min_entry = self._make_line_edit(str(self.optuna_settings["gamma_min"]))
        self.optuna_gamma_max_entry = self._make_line_edit(str(self.optuna_settings["gamma_max"]))
        self.optuna_cash_min_entry = self._make_line_edit(str(self.optuna_settings["cash_min"]))
        self.optuna_cash_max_entry = self._make_line_edit(str(self.optuna_settings["cash_max"]))
        self.optuna_pos_size_min_entry = self._make_line_edit(str(self.optuna_settings["position_size_min"]))
        self.optuna_pos_size_max_entry = self._make_line_edit(str(self.optuna_settings["position_size_max"]))
        self.optuna_layer_count_min_entry = self._make_line_edit(str(self.optuna_settings["layer_count_min"]))
        self.optuna_layer_count_max_entry = self._make_line_edit(str(self.optuna_settings["layer_count_max"]))
        self.optuna_layer_width_min_entry = self._make_line_edit(str(self.optuna_settings["layer_width_min"]))
        self.optuna_layer_width_max_entry = self._make_line_edit(str(self.optuna_settings["layer_width_max"]))

        optuna_form.addRow("Trials", self.optuna_trials_entry)
        optuna_form.addRow("Epochs Min", self.optuna_epochs_min_entry)
        optuna_form.addRow("Epochs Max", self.optuna_epochs_max_entry)
        optuna_form.addRow("LR Min", self.optuna_lr_min_entry)
        optuna_form.addRow("LR Max", self.optuna_lr_max_entry)
        optuna_form.addRow("Gamma Min", self.optuna_gamma_min_entry)
        optuna_form.addRow("Gamma Max", self.optuna_gamma_max_entry)
        optuna_form.addRow("Test Cash Min", self.optuna_cash_min_entry)
        optuna_form.addRow("Test Cash Max", self.optuna_cash_max_entry)
        optuna_form.addRow("Position Size Min", self.optuna_pos_size_min_entry)
        optuna_form.addRow("Position Size Max", self.optuna_pos_size_max_entry)
        optuna_form.addRow("Layer Count Min", self.optuna_layer_count_min_entry)
        optuna_form.addRow("Layer Count Max", self.optuna_layer_count_max_entry)
        optuna_form.addRow("Layer Width Min", self.optuna_layer_width_min_entry)
        optuna_form.addRow("Layer Width Max", self.optuna_layer_width_max_entry)
        optuna_layout.addLayout(optuna_form)

        self.optuna_save_model_checkbox = QCheckBox("Save best Optuna model")
        self.optuna_save_model_checkbox.setChecked(True)
        optuna_layout.addWidget(self.optuna_save_model_checkbox)

        optuna_gene_group = QGroupBox("Optuna Gene Search Ranges")
        optuna_gene_layout = QGridLayout(optuna_gene_group)
        optuna_gene_layout.setHorizontalSpacing(10)
        optuna_gene_layout.setVerticalSpacing(8)
        optuna_gene_layout.addWidget(QLabel("Gene"), 0, 0)
        optuna_gene_layout.addWidget(QLabel("Min"), 0, 1)
        optuna_gene_layout.addWidget(QLabel("Max"), 0, 2)
        self.optuna_gene_entries = {}
        for row_idx, (gene_name, bounds) in enumerate(self.current_gene_settings.items(), start=1):
            optuna_gene_layout.addWidget(QLabel(gene_name), row_idx, 0)
            min_entry = self._make_line_edit(str(bounds["min"]))
            max_entry = self._make_line_edit(str(bounds["max"]))
            self.optuna_gene_entries[gene_name] = {"min": min_entry, "max": max_entry}
            optuna_gene_layout.addWidget(min_entry, row_idx, 1)
            optuna_gene_layout.addWidget(max_entry, row_idx, 2)
        optuna_layout.addWidget(optuna_gene_group)

        self.mode_stack.addWidget(optuna_page)
        if optuna is None:
            self.mode_combo.model().item(1).setEnabled(False)
            optuna_hint.setText("Optuna is not installed. Manual evolution remains available.")
        outer.addWidget(self.mode_stack)

        self.train_button = QPushButton("Start Parallel Evolution")
        self.train_button.clicked.connect(self._start_training_thread)
        outer.addWidget(self.train_button)
        return group

    def _create_progress_group(self):
        group = QGroupBox("Population Progress")
        layout = QVBoxLayout(group)
        layout.setSpacing(10)

        self.progress_label = QLabel("Ready (0.0%)")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        layout.addWidget(self.progress_label)
        layout.addWidget(self.progress_bar)
        return group

    def _create_test_group(self):
        group = QGroupBox("3. Test Model")
        layout = QVBoxLayout(group)
        run_test_btn = QPushButton("Run Model Test")
        run_test_btn.setObjectName("secondary")
        run_test_btn.clicked.connect(self._run_model_test)
        layout.addWidget(run_test_btn)
        return group

    def _make_line_edit(self, value):
        entry = QLineEdit()
        entry.setText(value)
        return entry

    def _configure_axes(self):
        self.ax1.set_title("Agent Rewards (Population Race)")
        self.ax1.set_xlabel("Epoch")
        self.ax1.set_ylabel("Total Reward")
        self.ax1.grid(True, alpha=0.25)

        self.ax2.set_title("Agent Total Cash (Population Race)")
        self.ax2.set_xlabel("Epoch")
        self.ax2.set_ylabel("Total Cash ($)")
        self.ax2.grid(True, alpha=0.25)

    def _set_status(self, text):
        self.status_label.setText(text)

    def _set_training_enabled(self, enabled):
        self.train_button.setEnabled(enabled)

    def _on_mode_changed(self, index):
        self.mode_stack.setCurrentIndex(index)
        if index == 0:
            self.train_button.setText("Start Parallel Evolution")
        else:
            self.train_button.setText("Run Optuna Study")

    def _show_error(self, title, message):
        QMessageBox.critical(self, title, message)

    def _show_info(self, title, message):
        QMessageBox.information(self, title, message)

    def _finish_dialog(self, dialog, accepted):
        dialog.accept() if accepted else dialog.reject()

    def _append_text(self, text_widget, text):
        text_widget.append(text.rstrip())

    def _load_dataset_action(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select a CSV Dataset", "", "CSV files (*.csv)")
        if not path:
            return
        try:
            loaded_data = pd.read_csv(path)
            self.agent_class.validate_data(loaded_data, minimum_rows=200)
            self.loaded_data = loaded_data
            self.dataset_label.setText(f"Dataset: {os.path.basename(path)}")
            self._set_status("Dataset loaded successfully.")
        except Exception as exc:
            self._show_error("Error", f"Failed to load dataset: {exc}")

    def _load_bridge_settings(self):
        defaults = {"url": "http://WINDOWS-LAPTOP-IP:8765", "token": ""}
        try:
            if self.bridge_settings_path.exists():
                defaults.update(json.loads(self.bridge_settings_path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            pass
        return defaults

    def _save_bridge_settings(self, url, token):
        self.bridge_settings_path.parent.mkdir(parents=True, exist_ok=True)
        self.bridge_settings_path.write_text(
            json.dumps({"url": url, "token": token}, indent=2),
            encoding="utf-8",
        )
        try:
            os.chmod(self.bridge_settings_path, 0o600)
        except OSError:
            pass

    def _load_bridge_dataset_action(self):
        settings = self._load_bridge_settings()
        dialog = QDialog(self)
        dialog.setWindowTitle("MetaTrader 5 Bridge")
        dialog.resize(700, 680)
        layout = QVBoxLayout(dialog)

        connection_form = QFormLayout()
        url_entry = self._make_line_edit(settings["url"])
        token_entry = self._make_line_edit(settings["token"])
        token_entry.setEchoMode(QLineEdit.Password)
        connection_form.addRow("Windows Bridge URL", url_entry)
        connection_form.addRow("Bridge Token", token_entry)
        layout.addLayout(connection_form)

        network_note = QLabel(
            "The bridge is read-only. Use it only on a trusted private network and never port-forward its port."
        )
        network_note.setWordWrap(True)
        network_note.setObjectName("subtitle")
        layout.addWidget(network_note)

        search_row = QHBoxLayout()
        search_entry = self._make_line_edit("")
        search_entry.setPlaceholderText("Search symbols, descriptions, or market groups")
        search_btn = QPushButton("Connect & Search")
        search_row.addWidget(search_entry, 1)
        search_row.addWidget(search_btn)
        layout.addLayout(search_row)

        symbol_list = QListWidget()
        symbol_list.setSelectionMode(QAbstractItemView.MultiSelection)
        layout.addWidget(symbol_list, 1)

        options_form = QFormLayout()
        timeframe_combo = QComboBox()
        timeframe_combo.addItems(["M1", "M5", "M15", "M30", "H1", "H4", "D1"])
        timeframe_combo.setCurrentText("M30")
        days_entry = self._make_line_edit("365")
        options_form.addRow("Timeframe", timeframe_combo)
        options_form.addRow("History Days", days_entry)
        layout.addLayout(options_form)

        button_row = QHBoxLayout()
        load_btn = QPushButton("Load Selected Symbols")
        load_btn.setEnabled(False)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setObjectName("secondary")
        button_row.addWidget(load_btn)
        button_row.addWidget(cancel_btn)
        layout.addLayout(button_row)

        def connect_and_search():
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                client = MT5BridgeClient(url_entry.text(), token_entry.text())
                health = client.health()
                results = client.search_symbols(search_entry.text().strip(), limit=2000)
                symbol_list.clear()
                for result in results:
                    description = result.get("description") or result.get("path") or ""
                    item = QListWidgetItem(f"{result['name']}  |  {description}")
                    item.setData(Qt.UserRole, result["name"])
                    symbol_list.addItem(item)
                self.bridge_client = client
                self._save_bridge_settings(client.base_url, client.token)
                load_btn.setEnabled(bool(results))
                self._set_status(
                    f"MT5 bridge connected to {health.get('server', 'server')}; "
                    f"{len(results)} symbols found."
                )
            except Exception as exc:
                load_btn.setEnabled(False)
                self._show_error("MT5 Bridge Error", str(exc))
            finally:
                QApplication.restoreOverrideCursor()

        def load_selected():
            selected = [item.data(Qt.UserRole) for item in symbol_list.selectedItems()]
            if not selected:
                self._show_error("Selection Required", "Select at least one symbol from the list.")
                return
            try:
                days = int(days_entry.text().strip())
                if not 1 <= days <= 3650:
                    raise ValueError
            except ValueError:
                self._show_error("Invalid History", "History days must be between 1 and 3650.")
                return
            load_btn.setEnabled(False)
            search_btn.setEnabled(False)
            self._set_status(f"Downloading {len(selected)} MT5 symbols from the Windows bridge...")
            threading.Thread(
                target=self._bridge_loader_thread,
                args=(
                    self.bridge_client,
                    selected,
                    timeframe_combo.currentText(),
                    days,
                    dialog,
                ),
                daemon=True,
            ).start()

        search_btn.clicked.connect(connect_and_search)
        search_entry.returnPressed.connect(connect_and_search)
        load_btn.clicked.connect(load_selected)
        cancel_btn.clicked.connect(dialog.reject)
        dialog.exec()

    def _bridge_loader_thread(self, client, symbols, timeframe, days, dialog):
        try:
            datasets = {}
            for symbol in symbols:
                data = client.get_bars(symbol, timeframe=timeframe, days=days)
                self.agent_class.validate_data(data, minimum_rows=200)
                datasets[symbol] = data
            label = f"Dataset: MT5 Bridge ({len(datasets)} symbols, {timeframe})"
            self.signals.bridge_datasets_loaded.emit(datasets, dialog, label)
        except Exception as exc:
            self.signals.error_dialog.emit("MT5 Bridge Error", str(exc))
            self.signals.dialog_finished.emit(dialog, False)

    def _finish_bridge_load(self, datasets, dialog, label):
        self.loaded_data = datasets
        self.dataset_label.setText(label)
        self._set_status(f"Loaded {len(datasets)} symbols. Ready for multi-symbol training.")
        dialog.accept()

    def _load_mt5_dataset_action(self):
        if mt5 is None:
            self._show_error("Unavailable", "MetaTrader 5 is not supported on this platform.")
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("MT5 Connection Settings")
        dialog.resize(420, 320)
        layout = QVBoxLayout(dialog)

        form = QFormLayout()
        account_entry = self._make_line_edit("")
        password_entry = self._make_line_edit("")
        password_entry.setEchoMode(QLineEdit.Password)
        server_entry = self._make_line_edit("OANDA_UK-Live-1")
        ticker_entry = self._make_line_edit("EURUSD")
        days_entry = self._make_line_edit("30")

        form.addRow("Account Number", account_entry)
        form.addRow("Password", password_entry)
        form.addRow("Server", server_entry)
        form.addRow("Ticker Symbol", ticker_entry)
        form.addRow("Days of Data", days_entry)
        layout.addLayout(form)

        button_row = QHBoxLayout()
        connect_btn = QPushButton("Connect & Load Data")
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setObjectName("secondary")
        button_row.addWidget(connect_btn)
        button_row.addWidget(cancel_btn)
        layout.addLayout(button_row)

        def on_connect():
            try:
                account = int(account_entry.text().strip())
                password = password_entry.text().strip()
                server = server_entry.text().strip()
                ticker = ticker_entry.text().strip().upper()
                days_back = int(days_entry.text().strip())
            except Exception as exc:
                self._show_error("Error", f"An error occurred: {exc}")
                return

            connect_btn.setText("Connecting...")
            connect_btn.setEnabled(False)
            threading.Thread(
                target=self._mt5_data_loader_thread,
                args=(account, password, server, ticker, days_back, dialog),
                daemon=True,
            ).start()

        connect_btn.clicked.connect(on_connect)
        cancel_btn.clicked.connect(dialog.reject)
        dialog.exec()

    def _mt5_data_loader_thread(self, account, password, server, ticker, days_back, dialog):
        try:
            end_date = datetime.today()
            start_date = end_date - timedelta(days=days_back)

            if not mt5.initialize():
                raise Exception("MT5 initialize() failed")
            if not mt5.login(account, password, server=server):
                raise Exception("Failed to connect")

            ticks = mt5.copy_ticks_range(ticker, start_date, end_date, mt5.COPY_TICKS_ALL)
            if ticks is None or len(ticks) == 0:
                raise Exception("No tick data found")

            ticks_frame = pd.DataFrame(ticks)
            ticks_frame["time"] = pd.to_datetime(ticks_frame["time"], unit="s")
            ticks_frame = ticks_frame.set_index("time")
            ticks_frame.index = pd.DatetimeIndex(ticks_frame.index)

            trade_price = ticks_frame["last"].where(ticks_frame["last"] > 0)
            midpoint = (ticks_frame["bid"] + ticks_frame["ask"]) / 2
            ticks_frame["price"] = trade_price.fillna(midpoint)

            ohlcv = pd.DataFrame()
            ohlcv["open"] = ticks_frame["price"].resample("1min").first()
            ohlcv["high"] = ticks_frame["price"].resample("1min").max()
            ohlcv["low"] = ticks_frame["price"].resample("1min").min()
            ohlcv["close"] = ticks_frame["price"].resample("1min").last()
            ohlcv["volume"] = ticks_frame["volume_real"].resample("1min").sum()
            ohlcv = ohlcv.dropna(how="any").reset_index()
            self.agent_class.validate_data(ohlcv, minimum_rows=200)
            self.loaded_data = ohlcv
            self.signals.dataset_label_changed.emit(f"Dataset: MT5 {ticker} ({len(ohlcv)} records)")
            self.signals.status_changed.emit(f"MT5 dataset loaded successfully: {ticker}")
            self.signals.dialog_finished.emit(dialog, True)
        except Exception as exc:
            self.signals.error_dialog.emit("MT5 Connection Error", f"Failed to load MT5 data:\n\n{exc}")
            self.signals.dialog_finished.emit(dialog, False)
        finally:
            if mt5 is not None:
                mt5.shutdown()

    def _load_model_action(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select a Model File", "", "PyTorch models (*.pth)")
        if not path:
            return
        try:
            dummy_config = self._generate_initial_population(1)[0]
            self.agent_instance = self.agent_class(
                epochs=1,
                lr=0.001,
                GAMMA=0.9,
                update_plots=None,
                allow_stacking=False,
                genes=dummy_config["genes"],
                feature_profile=dummy_config["feature_profile"],
                hidden_layers=dummy_config["hidden_layers"],
            )
            self.agent_instance.load(path)
            self.loaded_model_path = path
            hidden_layers_text = ",".join(str(layer) for layer in self.agent_instance.hidden_layers)
            self.model_label.setText(
                f"Model: {os.path.basename(path)} [{self.agent_instance.feature_profile} | {hidden_layers_text}]"
            )
            self._set_status("Model loaded successfully. Ready to test.")
        except Exception as exc:
            self._show_error("Error", f"Failed to load model:\n{exc}")

    def _generate_initial_population(self, size):
        pop = []
        profiles = list(self.feature_profiles)
        random.Random(self.random_seed).shuffle(profiles)
        for idx in range(size):
            pop.append(
                {
                    "genes": self._generate_random_genes(),
                    "feature_profile": profiles[idx % len(profiles)],
                    "hidden_layers": list(self.current_hidden_layers),
                    "seed": self.random_seed + idx,
                }
            )
        return pop

    def _breed(self, p1, p2):
        child_genes = {}
        for key in p1["genes"].keys():
            blend = random.random()
            child_genes[key] = (p1["genes"][key] * blend) + (p2["genes"][key] * (1 - blend))
            if random.random() < 0.2:
                child_genes[key] *= random.uniform(0.8, 1.2)
            bounds = self.current_gene_settings[key]
            child_genes[key] = min(max(child_genes[key], bounds["min"]), bounds["max"])

        if random.random() < 0.15:
            child_profile = random.choice(self.allowed_profiles)
        else:
            child_profile = random.choice([p1["feature_profile"], p2["feature_profile"]])
            if child_profile not in self.allowed_profiles:
                child_profile = random.choice(self.allowed_profiles)

        return {
            "genes": child_genes,
            "feature_profile": child_profile,
            "hidden_layers": self._breed_hidden_layers(p1["hidden_layers"], p2["hidden_layers"]),
            "seed": self.random_seed + random.randint(1, 1_000_000),
        }

    def _parse_hidden_layers(self):
        raw_value = self.hidden_layers_entry.text().strip()
        if not raw_value:
            raise ValueError("Hidden layers cannot be empty.")

        hidden_layers = []
        for part in raw_value.split(","):
            parsed = int(part.strip())
            if parsed <= 0:
                raise ValueError("Hidden layer sizes must be positive integers.")
            hidden_layers.append(parsed)

        if not hidden_layers:
            raise ValueError("Please enter at least one hidden layer size.")
        if len(hidden_layers) > 8 or any(size > 4096 for size in hidden_layers):
            raise ValueError("Use at most 8 hidden layers with no more than 4096 units each.")
        return hidden_layers

    def _parse_gene_settings(self):
        settings = {}
        for gene_name, entry_pair in self.gene_entries.items():
            min_value = float(entry_pair["min"].text().strip())
            max_value = float(entry_pair["max"].text().strip())
            if min_value > max_value:
                raise ValueError(f"{gene_name} min must be less than or equal to max.")
            settings[gene_name] = {"min": min_value, "max": max_value}
        return settings

    def _parse_optuna_gene_settings(self):
        settings = {}
        for gene_name, entry_pair in self.optuna_gene_entries.items():
            min_value = float(entry_pair["min"].text().strip())
            max_value = float(entry_pair["max"].text().strip())
            if min_value > max_value:
                raise ValueError(f"{gene_name} min must be less than or equal to max.")
            settings[gene_name] = {"min": min_value, "max": max_value}
        return settings

    def _parse_optuna_settings(self):
        settings = {
            "trials": int(self.optuna_trials_entry.text().strip()),
            "epochs_min": int(self.optuna_epochs_min_entry.text().strip()),
            "epochs_max": int(self.optuna_epochs_max_entry.text().strip()),
            "lr_min": float(self.optuna_lr_min_entry.text().strip()),
            "lr_max": float(self.optuna_lr_max_entry.text().strip()),
            "gamma_min": float(self.optuna_gamma_min_entry.text().strip()),
            "gamma_max": float(self.optuna_gamma_max_entry.text().strip()),
            "cash_min": float(self.optuna_cash_min_entry.text().strip()),
            "cash_max": float(self.optuna_cash_max_entry.text().strip()),
            "position_size_min": float(self.optuna_pos_size_min_entry.text().strip()),
            "position_size_max": float(self.optuna_pos_size_max_entry.text().strip()),
            "layer_count_min": int(self.optuna_layer_count_min_entry.text().strip()),
            "layer_count_max": int(self.optuna_layer_count_max_entry.text().strip()),
            "layer_width_min": int(self.optuna_layer_width_min_entry.text().strip()),
            "layer_width_max": int(self.optuna_layer_width_max_entry.text().strip()),
        }

        range_pairs = [
            ("epochs_min", "epochs_max"),
            ("lr_min", "lr_max"),
            ("gamma_min", "gamma_max"),
            ("cash_min", "cash_max"),
            ("position_size_min", "position_size_max"),
            ("layer_count_min", "layer_count_max"),
            ("layer_width_min", "layer_width_max"),
        ]
        for min_key, max_key in range_pairs:
            if settings[min_key] > settings[max_key]:
                raise ValueError(f"{min_key} must be <= {max_key}.")
        if settings["trials"] <= 0:
            raise ValueError("Optuna trials must be greater than zero.")
        if settings["epochs_min"] <= 0 or settings["lr_min"] <= 0 or settings["cash_min"] <= 0:
            raise ValueError("Epochs, learning rate, and cash ranges must be positive.")
        if settings["layer_count_min"] <= 0 or settings["layer_count_max"] > 8:
            raise ValueError("Optuna layer count must stay between 1 and 8.")
        if settings["layer_width_min"] <= 0 or settings["layer_width_max"] > 4096:
            raise ValueError("Optuna layer width must stay between 1 and 4096.")
        return settings

    def _generate_random_genes(self):
        return {
            gene_name: random.uniform(bounds["min"], bounds["max"])
            for gene_name, bounds in self.current_gene_settings.items()
        }

    def _breed_hidden_layers(self, layers1, layers2):
        if random.random() < 0.15:
            return list(self.current_hidden_layers)

        min_depth = min(len(layers1), len(layers2))
        blended_layers = []
        for idx in range(min_depth):
            blended_layers.append(max(1, int(round((layers1[idx] + layers2[idx]) / 2))))

        return blended_layers or list(self.current_hidden_layers)

    def _get_top_profiles(self, fitness_scores, top_n=3):
        profile_scores = {}
        for item in fitness_scores:
            profile = item["config"]["feature_profile"]
            profile_scores.setdefault(profile, []).append(item["score"])

        ranked_profiles = sorted(profile_scores.items(), key=lambda entry: np.mean(entry[1]), reverse=True)
        return [profile for profile, _ in ranked_profiles[:top_n]]

    def _build_next_population(self, fitness_scores, population_size):
        profile_elites = []
        for profile in self.allowed_profiles:
            winner = next(
                (item for item in fitness_scores if item["config"]["feature_profile"] == profile),
                None,
            )
            if winner is not None:
                profile_elites.append(winner["config"])
        if not profile_elites:
            profile_elites = [fitness_scores[0]["config"]]

        new_population = list(profile_elites[:population_size])
        while len(new_population) < population_size:
            p1 = random.choice(profile_elites)
            p2 = random.choice(profile_elites)
            child = self._breed(p1, p2)
            child["feature_profile"] = self.allowed_profiles[
                (len(new_population) - len(profile_elites)) % len(self.allowed_profiles)
            ]
            new_population.append(child)
        return new_population

    def _split_dataset(self, data_df):
        if isinstance(data_df, dict):
            train_sets = {}
            validation_sets = {}
            test_sets = {}
            for name, dataset in data_df.items():
                train_sets[name], validation_sets[name], test_sets[name] = self._split_dataset(dataset)
            return train_sets, validation_sets, test_sets

        self.agent_class.validate_data(data_df, minimum_rows=200)
        train_end = int(len(data_df) * 0.70)
        validation_end = int(len(data_df) * 0.85)
        train_data = data_df.iloc[:train_end].reset_index(drop=True)
        validation_data = data_df.iloc[train_end:validation_end].reset_index(drop=True)
        test_data = data_df.iloc[validation_end:].reset_index(drop=True)
        for split in (train_data, validation_data, test_data):
            self.agent_class.validate_data(split, minimum_rows=30)
        return train_data, validation_data, test_data

    def _compute_epoch_stats(self, histories):
        non_empty = [hist for hist in histories if hist]
        if not non_empty:
            return None

        max_len = max(len(hist) for hist in non_empty)
        means = []
        stds = []
        epochs = list(range(1, max_len + 1))

        for epoch_idx in range(max_len):
            values = [hist[epoch_idx] for hist in non_empty if len(hist) > epoch_idx]
            means.append(float(np.mean(values)))
            stds.append(float(np.std(values)))

        return epochs, means, stds

    def _start_training_thread(self):
        if self.loaded_data is None:
            self._show_error("Warning", "Please load a dataset before training.")
            return

        if self.mode_combo.currentIndex() == 1:
            self._start_optuna_thread()
            return

        try:
            self.pop_size = int(self.pop_entry.text())
            gens = int(self.gen_entry.text())
            self.target_epochs = int(self.epochs_entry.text())
            seed_cash = float(self.cash_entry.text())
            lr = float(self.lr_entry.text())
            gamma = float(self.gamma_entry.text())
            stacking = self.allow_stacking_checkbox.isChecked()
            should_save = self.save_model_checkbox.isChecked()
            self.current_hidden_layers = self._parse_hidden_layers()
            self.current_gene_settings = self._parse_gene_settings()
            if self.pop_size < len(self.feature_profiles):
                raise ValueError(
                    f"Population size must be at least {len(self.feature_profiles)} "
                    "so every feature profile is represented."
                )
            if gens <= 0 or self.target_epochs <= 0:
                raise ValueError("Generations and epochs must be greater than zero.")
            if self.pop_size > 64:
                raise ValueError("Population size cannot exceed 64.")
            if seed_cash <= 0 or lr <= 0 or not 0 <= gamma <= 1:
                raise ValueError("Cash/LR must be positive and gamma must be between 0 and 1.")
            self._split_dataset(self.loaded_data)
        except ValueError as exc:
            self._show_error("Error", str(exc))
            return

        self.train_button.setEnabled(False)
        self.population_configs = self._generate_initial_population(self.pop_size)
        self.allowed_profiles = list(self.feature_profiles)
        self.pop_profits = [[] for _ in range(self.pop_size)]
        self.pop_rewards = [[] for _ in range(self.pop_size)]
        self._init_plot_lines(self.pop_size)

        self.is_evolving = True
        self.poll_timer.start()
        self.training_thread = threading.Thread(
            target=self._genetic_training_task,
            args=(self.loaded_data.copy(), gens, lr, gamma, stacking, should_save, seed_cash, self.population_configs),
            daemon=True,
        )
        self.training_thread.start()

    def _start_optuna_thread(self):
        if optuna is None:
            self._show_error("Unavailable", "Install Optuna to use tuning mode.")
            return
        try:
            self.optuna_settings = self._parse_optuna_settings()
            self.current_gene_settings = self._parse_optuna_gene_settings()
            allow_stacking = self.allow_stacking_checkbox.isChecked()
            should_save = self.optuna_save_model_checkbox.isChecked()
            if not 0 < self.optuna_settings["position_size_min"] <= self.optuna_settings["position_size_max"] <= 1:
                raise ValueError("Position size range must stay between 0 and 1.")
            if not 0 <= self.optuna_settings["gamma_min"] <= self.optuna_settings["gamma_max"] <= 1:
                raise ValueError("Gamma range must stay between 0 and 1.")
            self._split_dataset(self.loaded_data)
        except ValueError as exc:
            self._show_error("Error", str(exc))
            return

        self.pop_size = self.optuna_settings["trials"]
        self.target_epochs = self.optuna_settings["epochs_max"]
        self.population_configs = [
            {
                "genes": {},
                "feature_profile": "pending",
                "hidden_layers": [],
            }
            for _ in range(self.pop_size)
        ]
        self.pop_profits = [[] for _ in range(self.pop_size)]
        self.pop_rewards = [[] for _ in range(self.pop_size)]
        self._init_plot_lines(self.pop_size)
        self.allowed_profiles = list(self.feature_profiles)

        self.train_button.setEnabled(False)
        self.is_evolving = True
        self.poll_timer.start()
        self.training_thread = threading.Thread(
            target=self._optuna_training_task,
            args=(self.loaded_data.copy(), allow_stacking, should_save),
            daemon=True,
        )
        self.training_thread.start()

    def _init_plot_lines(self, pop_size):
        self.ax1.clear()
        self.ax2.clear()
        self._configure_axes()

        self.reward_lines = []
        self.profit_lines = []
        cmap = plt.get_cmap("tab10")

        for i in range(pop_size):
            color = cmap(i % 10)
            label = f"Agent {i + 1}"
            if i < len(self.population_configs):
                profile = self.population_configs[i]["feature_profile"]
                label = f"Agent {i + 1} ({profile})"
            r_line, = self.ax1.plot([], [], color=color, alpha=0.7, linewidth=1.5, label=label)
            p_line, = self.ax2.plot([], [], color=color, alpha=0.7, linewidth=1.5, label=label)
            self.reward_lines.append(r_line)
            self.profit_lines.append(p_line)

        self.reward_mean_line, = self.ax1.plot([], [], color="black", linewidth=2.5, label="Mean")
        self.profit_mean_line, = self.ax2.plot([], [], color="black", linewidth=2.5, label="Mean")
        self.ax1.legend(loc="upper left", fontsize="small", ncol=2)
        self.canvas.draw_idle()

    def _get_agent_callback(self, idx):
        def callback(profit_hist, reward_hist):
            with self.history_lock:
                self.pop_profits[idx] = list(profit_hist)
                self.pop_rewards[idx] = list(reward_hist)

        return callback

    def _train_single_agent(self, idx, agent_config, train_data, validation_data, lr, gamma, allow_stacking, seed_cash):
        agent = self.agent_class(
            epochs=self.target_epochs,
            lr=lr,
            GAMMA=gamma,
            update_plots=self._get_agent_callback(idx),
            allow_stacking=allow_stacking,
            genes=agent_config["genes"],
            start_cash=seed_cash,
            feature_profile=agent_config["feature_profile"],
            hidden_layers=agent_config["hidden_layers"],
            seed=agent_config["seed"],
        )

        agent.run_training(train_data)

        if agent.is_destroyed:
            score = -1000000.0 + agent.steps_survived
        else:
            test_results = agent.test_multiple(validation_data)
            try:
                score = float(test_results)
            except Exception:
                score = 0.0

        return {
            "config": agent_config,
            "score": score,
            "model_state": {k: v.cpu().clone() for k, v in agent.model.state_dict().items()},
        }

    def _sample_optuna_config(self, trial):
        layer_count = trial.suggest_int(
            "layer_count",
            self.optuna_settings["layer_count_min"],
            self.optuna_settings["layer_count_max"],
        )
        hidden_layers = [
            trial.suggest_int(
                f"layer_{idx}_width",
                self.optuna_settings["layer_width_min"],
                self.optuna_settings["layer_width_max"],
            )
            for idx in range(layer_count)
        ]
        return {
            "epochs": trial.suggest_int("epochs", self.optuna_settings["epochs_min"], self.optuna_settings["epochs_max"]),
            "lr": trial.suggest_float("lr", self.optuna_settings["lr_min"], self.optuna_settings["lr_max"], log=True),
            "gamma": trial.suggest_float("gamma", self.optuna_settings["gamma_min"], self.optuna_settings["gamma_max"]),
            "start_cash": trial.suggest_float("start_cash", self.optuna_settings["cash_min"], self.optuna_settings["cash_max"]),
            "position_size": trial.suggest_float(
                "position_size",
                self.optuna_settings["position_size_min"],
                self.optuna_settings["position_size_max"],
            ),
            "feature_profile": trial.suggest_categorical("feature_profile", self.feature_profiles),
            "hidden_layers": hidden_layers,
            "seed": self.random_seed + trial.number,
            "genes": {
                gene_name: trial.suggest_float(gene_name, bounds["min"], bounds["max"])
                for gene_name, bounds in self.current_gene_settings.items()
            },
        }

    def _run_optuna_trial(self, trial_index, config, train_data, validation_data, allow_stacking):
        self.population_configs[trial_index] = {
            "genes": config["genes"],
            "feature_profile": config["feature_profile"],
            "hidden_layers": config["hidden_layers"],
            "seed": config["seed"],
        }
        agent = self.agent_class(
            epochs=config["epochs"],
            lr=config["lr"],
            GAMMA=config["gamma"],
            update_plots=self._get_agent_callback(trial_index),
            allow_stacking=allow_stacking,
            genes=config["genes"],
            start_cash=config["start_cash"],
            feature_profile=config["feature_profile"],
            hidden_layers=config["hidden_layers"],
            seed=config["seed"],
        )
        agent.positionsize = config["position_size"]
        agent.run_training(train_data)

        if agent.is_destroyed:
            score = -1000000.0 + agent.steps_survived
        else:
            agent.start_cash = config["start_cash"]
            agent.positionsize = config["position_size"]
            score = float(agent.test_multiple(validation_data))

        return score, agent

    def _optuna_training_task(self, data_df, allow_stacking, should_save):
        best_state = None
        best_config = None
        best_score = -float("inf")

        try:
            train_data, validation_data, test_data = self._split_dataset(data_df)
            study = optuna.create_study(direction="maximize")

            def objective(trial):
                nonlocal best_state, best_config, best_score
                config = self._sample_optuna_config(trial)
                self.signals.status_changed.emit(
                    f"Status: Optuna trial {trial.number + 1}/{self.optuna_settings['trials']} searching..."
                )
                score, agent = self._run_optuna_trial(
                    trial.number, config, train_data, validation_data, allow_stacking
                )
                trial.set_user_attr("feature_profile", config["feature_profile"])
                trial.set_user_attr("hidden_layers", config["hidden_layers"])
                trial.set_user_attr("position_size", config["position_size"])
                if score > best_score:
                    best_score = score
                    best_config = config
                    best_state = {k: v.cpu().clone() for k, v in agent.model.state_dict().items()}
                return score

            study.optimize(objective, n_trials=self.optuna_settings["trials"])
            self.best_optuna_result = {
                "best_value": study.best_value,
                "best_params": study.best_params,
                "best_trial": study.best_trial.number,
            }

            if best_config is not None:
                final_agent = self.agent_class(
                    epochs=best_config["epochs"],
                    lr=best_config["lr"],
                    GAMMA=best_config["gamma"],
                    allow_stacking=allow_stacking,
                    genes=best_config["genes"],
                    start_cash=best_config["start_cash"],
                    feature_profile=best_config["feature_profile"],
                    hidden_layers=best_config["hidden_layers"],
                    seed=best_config["seed"],
                )
                final_agent.positionsize = best_config["position_size"]
                final_agent.set_model_state(best_state)
                final_test_score = final_agent.test_multiple(test_data)
                self.allowed_profiles = [best_config["feature_profile"]]
                self.signals.status_changed.emit(
                    f"Optuna complete! Validation: ${best_score:.2f} | "
                    f"Held-out test: ${final_test_score:.2f} | "
                    f"Trial {study.best_trial.number + 1} | Profile: {best_config['feature_profile']}"
                )
                if should_save and best_state is not None:
                    os.makedirs("./models", exist_ok=True)
                    save_path = "./models/KingGambit_Optuna_Best.pth"
                    self.agent_instance = self.agent_class(
                        epochs=best_config["epochs"],
                        lr=best_config["lr"],
                        GAMMA=best_config["gamma"],
                        update_plots=None,
                        allow_stacking=allow_stacking,
                        genes=best_config["genes"],
                        start_cash=best_config["start_cash"],
                        feature_profile=best_config["feature_profile"],
                        hidden_layers=best_config["hidden_layers"],
                        seed=best_config["seed"],
                    )
                    self.agent_instance.positionsize = best_config["position_size"]
                    self.agent_instance.set_model_state(best_state)
                    self.agent_instance.save(save_path)
                    self.loaded_model_path = save_path
                    layers_text = ",".join(str(layer) for layer in best_config["hidden_layers"])
                    self.signals.model_label_changed.emit(
                        f"Model: {os.path.basename(save_path)} [{best_config['feature_profile']} | {layers_text}]"
                    )
            else:
                self.signals.status_changed.emit("Optuna finished without a valid best configuration.")
        except Exception as exc:
            self.signals.status_changed.emit(f"Error: {exc}")
        finally:
            self.is_evolving = False
            self.signals.training_button_enabled.emit(True)

    def _genetic_training_task(self, data_df, generations, lr, gamma, allow_stacking, should_save, seed_cash, initial_population):
        try:
            train_data, validation_data, test_data = self._split_dataset(data_df)
            population = initial_population
            best_overall_score = -float("inf")
            best_model_state = None
            best_config = None

            for gen in range(generations):
                self.signals.status_changed.emit(f"Status: Generation {gen + 1}/{generations} (Qt Parallel Racing...)")
                self.pop_profits = [[] for _ in range(self.pop_size)]
                self.pop_rewards = [[] for _ in range(self.pop_size)]
                self.population_configs = population

                fitness_scores = []
                cpu_workers = max(1, (os.cpu_count() or 2) // 2)
                max_workers = 1 if torch.cuda.is_available() else min(self.pop_size, cpu_workers)
                if not torch.cuda.is_available():
                    torch.set_num_threads(max(1, (os.cpu_count() or 2) // max_workers))
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = [
                        executor.submit(
                            self._train_single_agent,
                            idx,
                            agent_config,
                            train_data,
                            validation_data,
                            lr,
                            gamma,
                            allow_stacking,
                            seed_cash,
                        )
                        for idx, agent_config in enumerate(population)
                    ]
                    for future in futures:
                        fitness_scores.append(future.result())

                fitness_scores.sort(key=lambda x: x["score"], reverse=True)
                top_2 = fitness_scores[:2]
                self.allowed_profiles = self._get_top_profiles(fitness_scores, top_n=min(3, len(self.feature_profiles)))

                if top_2[0]["score"] > best_overall_score:
                    best_overall_score = top_2[0]["score"]
                    best_config = top_2[0]["config"]
                    best_model_state = top_2[0]["model_state"]

                if gen < generations - 1:
                    population = self._build_next_population(fitness_scores, self.pop_size)

            self.is_evolving = False
            surviving_profiles = ", ".join(self.allowed_profiles)
            best_profile = best_config["feature_profile"] if best_config else "unknown"
            final_agent = self.agent_class(
                epochs=1,
                lr=lr,
                GAMMA=gamma,
                allow_stacking=allow_stacking,
                genes=best_config["genes"],
                start_cash=seed_cash,
                feature_profile=best_config["feature_profile"],
                hidden_layers=best_config["hidden_layers"],
                seed=best_config["seed"],
            )
            final_agent.set_model_state(best_model_state)
            final_test_score = final_agent.test_multiple(test_data)
            self.signals.status_changed.emit(
                f"Evolution Complete! Validation: ${best_overall_score:.2f} | "
                f"Held-out test: ${final_test_score:.2f} | Best Profile: {best_profile} | "
                f"Top Profiles: {surviving_profiles}"
            )

            if should_save and best_model_state is not None:
                os.makedirs("./models", exist_ok=True)
                save_path = "./models/KingGambit_GA_Best.pth"
                self.agent_instance = self.agent_class(
                    epochs=1,
                    lr=lr,
                    GAMMA=gamma,
                    update_plots=None,
                    allow_stacking=allow_stacking,
                    genes=best_config["genes"],
                    start_cash=seed_cash,
                    feature_profile=best_config["feature_profile"],
                    hidden_layers=best_config["hidden_layers"],
                    seed=best_config["seed"],
                )
                self.agent_instance.set_model_state(best_model_state)
                self.agent_instance.save(save_path)
                self.loaded_model_path = save_path
                layers_text = ",".join(str(layer) for layer in best_config["hidden_layers"])
                self.signals.model_label_changed.emit(
                    f"Model: {os.path.basename(save_path)} [{best_profile} | {layers_text}]"
                )
        except Exception as exc:
            self.is_evolving = False
            self.signals.status_changed.emit(f"Error: {exc}")
        finally:
            self.is_evolving = False
            self.signals.training_button_enabled.emit(True)

    def _poll_ui_updates(self):
        if not self.is_evolving:
            self.poll_timer.stop()
            return

        total_epochs_done = 0
        for i in range(self.pop_size):
            p_hist = self.pop_profits[i]
            r_hist = self.pop_rewards[i]
            total_epochs_done += len(p_hist)
            if i < len(self.population_configs):
                profile = self.population_configs[i]["feature_profile"]
                self.reward_lines[i].set_label(f"Agent {i + 1} ({profile})")
                self.profit_lines[i].set_label(f"Agent {i + 1} ({profile})")

            if p_hist:
                epochs = range(1, len(p_hist) + 1)
                self.profit_lines[i].set_data(epochs, p_hist)
                self.reward_lines[i].set_data(epochs, r_hist)

        reward_stats = self._compute_epoch_stats(self.pop_rewards)
        profit_stats = self._compute_epoch_stats(self.pop_profits)

        if self.reward_std_band is not None:
            self.reward_std_band.remove()
            self.reward_std_band = None
        if self.profit_std_band is not None:
            self.profit_std_band.remove()
            self.profit_std_band = None

        if reward_stats:
            epochs, mean_values, std_values = reward_stats
            lower = [m - s for m, s in zip(mean_values, std_values)]
            upper = [m + s for m, s in zip(mean_values, std_values)]
            self.reward_mean_line.set_data(epochs, mean_values)
            self.reward_std_band = self.ax1.fill_between(epochs, lower, upper, color="black", alpha=0.12)
        else:
            self.reward_mean_line.set_data([], [])

        if profit_stats:
            epochs, mean_values, std_values = profit_stats
            lower = [m - s for m, s in zip(mean_values, std_values)]
            upper = [m + s for m, s in zip(mean_values, std_values)]
            self.profit_mean_line.set_data(epochs, mean_values)
            self.profit_std_band = self.ax2.fill_between(epochs, lower, upper, color="black", alpha=0.12)
        else:
            self.profit_mean_line.set_data([], [])

        expected_total = self.pop_size * self.target_epochs
        if expected_total > 0:
            pct = (total_epochs_done / expected_total) * 100
            self.progress_bar.setValue(int(min(100, pct)))
            self.progress_label.setText(f"Population Progress: {total_epochs_done}/{expected_total} Epochs ({pct:.1f}%)")

        self.ax1.relim()
        self.ax1.autoscale_view()
        self.ax2.relim()
        self.ax2.autoscale_view()
        self.canvas.draw_idle()

    def _run_model_test(self):
        if self.agent_instance is None or self.loaded_model_path is None:
            self._show_error("Warning", "Please load a trained model first.")
            return
        if self.loaded_data is None:
            self._show_error("Warning", "Please load a dataset to test on.")
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Model Test Configuration")
        dialog.resize(680, 540)
        layout = QVBoxLayout(dialog)

        form = QFormLayout()
        episodes_entry = self._make_line_edit("1")
        cash_entry = self._make_line_edit("100")
        share_size_entry = self._make_line_edit("0.01")
        form.addRow("Number of Episodes", episodes_entry)
        form.addRow("Starting Cash", cash_entry)
        form.addRow("Position Size (0-1)", share_size_entry)
        layout.addLayout(form)

        results_text = QTextEdit()
        results_text.setReadOnly(True)
        results_text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(results_text, 1)

        button_row = QHBoxLayout()
        run_btn = QPushButton("Run Test")
        close_btn = QPushButton("Close")
        close_btn.setObjectName("secondary")
        button_row.addWidget(run_btn)
        button_row.addWidget(close_btn)
        layout.addLayout(button_row)

        def run_test():
            try:
                episodes = int(episodes_entry.text().strip())
                start_cash = float(cash_entry.text().strip())
                position_size = float(share_size_entry.text().strip())
            except ValueError:
                self._show_error("Error", "Please enter valid test settings.")
                return

            results_text.clear()
            results_text.append("Running test...")
            threading.Thread(
                target=self._run_test_thread,
                args=(results_text, episodes, start_cash, position_size),
                daemon=True,
            ).start()

        run_btn.clicked.connect(run_test)
        close_btn.clicked.connect(dialog.accept)
        dialog.exec()

    def _run_test_thread(self, results_text, episodes, start_cash, position_size):
        try:
            if episodes <= 0:
                raise ValueError("Episodes must be greater than zero.")
            if not 0 < position_size <= 1:
                raise ValueError("Position size must be between 0 and 1.")

            profits = []
            for _ in range(episodes):
                test_agent = self.agent_class(
                    epochs=1,
                    lr=self.agent_instance.LR,
                    GAMMA=self.agent_instance.gamma,
                    update_plots=None,
                    allow_stacking=self.agent_instance.allow_stacking,
                    genes=self.agent_instance.genes,
                    start_cash=start_cash,
                    feature_profile=self.agent_instance.feature_profile,
                    hidden_layers=self.agent_instance.hidden_layers,
                )
                test_agent.load(self.loaded_model_path)
                test_agent.start_cash = start_cash
                test_agent.positionsize = position_size
                test_data = (
                    {name: dataset.copy() for name, dataset in self.loaded_data.items()}
                    if isinstance(self.loaded_data, dict)
                    else self.loaded_data.copy()
                )
                profits.append(test_agent.test_multiple(test_data))

            avg_profit = float(np.mean(profits))
            last_profit = profits[-1]
            message = (
                "\nTest completed!\n"
                f"Episodes: {episodes}\n"
                f"Feature Profile: {self.agent_instance.feature_profile}\n"
                f"Hidden Layers: {', '.join(str(layer) for layer in self.agent_instance.hidden_layers)}\n"
                f"Average Net Profit: ${avg_profit:.2f}\n"
                f"Last Episode Net Profit: ${last_profit:.2f}\n"
            )
            self.signals.append_text.emit(results_text, message)
        except Exception as exc:
            self.signals.append_text.emit(results_text, f"\nError: {exc}")
