import sys, csv
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QStackedWidget, QTableWidget, QTableWidgetItem, QMessageBox,
    QComboBox, QDoubleSpinBox, QSpinBox, QProgressBar, QTextEdit, QFormLayout, QGroupBox,
    QFileDialog, QLineEdit, QScrollArea, QTabWidget)
from .config import FEATURES, FEATURE_INFO, FEATURE_GROUPS, DATA_DIR, RESULTS_DIR, MODEL_DIR
from .data_service import load_splits, arrays
from .workers import TrainingWorker
from .algorithms import load_model, load_model_metadata, save_model, inverse_signed_log, metrics
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

STYLE = """
QMainWindow, QWidget { background: #111827; color: #f3f4f6; font-family: Segoe UI; font-size: 10pt; }
QLabel { color: #f3f4f6; }
QLabel#title { font-size: 22pt; font-weight: 700; color: #ffffff; }
QLabel#muted { color: #cbd5e1; }
QPushButton { color: #ffffff; background: #2563eb; border: 1px solid #3b82f6; border-radius: 8px; padding: 10px 14px; font-weight: 600; }
QPushButton:hover { background: #1d4ed8; }
QPushButton:disabled { color: #94a3b8; background: #334155; border-color: #475569; }
QGroupBox { color: #f8fafc; background: #1e293b; border: 1px solid #475569; border-radius: 10px; margin-top: 12px; padding: 12px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; color: #bfdbfe; }
QTableWidget, QTextEdit, QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox { color: #f8fafc; background: #0f172a; selection-background-color: #1d4ed8; border: 1px solid #64748b; border-radius: 6px; padding: 6px; gridline-color: #475569; }
QComboBox QAbstractItemView { color: #f8fafc; background: #0f172a; selection-background-color: #1d4ed8; }
QHeaderView::section { color: #ffffff; background: #334155; padding: 7px; border: 1px solid #475569; }
QProgressBar { color: #ffffff; background: #0f172a; border: 1px solid #64748b; border-radius: 6px; text-align: center; }
QProgressBar::chunk { background: #2563eb; border-radius: 5px; }
QScrollArea { border: none; background: transparent; }
QTabWidget::pane { background: #1e293b; border: 1px solid #475569; border-radius: 8px; }
QTabBar::tab { color: #cbd5e1; background: #0f172a; border: 1px solid #475569; padding: 9px 16px; margin-right: 3px; border-top-left-radius: 6px; border-top-right-radius: 6px; }
QTabBar::tab:selected { color: #ffffff; background: #2563eb; border-color: #3b82f6; }
QTabBar::tab:hover:!selected { color: #ffffff; background: #334155; }
"""

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Revenue Forecast — ручные ML-алгоритмы")
        self.resize(1320, 850)
        self.splits = None
        self.results = {}
        self.models = {}
        self.loaded_models = {}
        self._build()
        self.restore_saved_models()

    def _build(self):
        central = QWidget(); self.setCentralWidget(central)
        outer = QHBoxLayout(central); outer.setContentsMargins(0,0,0,0); outer.setSpacing(0)
        side = QWidget(); side.setFixedWidth(235); side.setStyleSheet("background:#0b1220;")
        sl = QVBoxLayout(side); sl.setContentsMargins(18,24,18,18)
        brand = QLabel("REVENUE\nFORECAST"); brand.setStyleSheet("font-size:18pt;font-weight:800;color:#77b7ff;")
        sl.addWidget(brand); sl.addSpacing(25)
        self.stack = QStackedWidget()
        self.pages = {}
        for key, label in [("home","Обзор"),("train","Обучение моделей"),("forecast","Прогноз"),("compare","Сравнение"),("analysis","Анализ ошибок")]:
            b = QPushButton(label); b.clicked.connect(lambda checked=False, k=key: self.show_page(k)); sl.addWidget(b)
        sl.addStretch()
        sl.addWidget(QLabel("Ручные алгоритмы\nNumPy · PySide6"))
        outer.addWidget(side); outer.addWidget(self.stack,1)
        self.pages["home"] = self._home_page()
        self.pages["train"] = self._train_page()
        self.pages["forecast"] = self._forecast_page()
        self.pages["compare"] = self._compare_page()
        self.pages["analysis"] = self._analysis_page()
        for p in self.pages.values(): self.stack.addWidget(p)
        self.show_page("home")

    def _page(self, title, subtitle):
        w=QWidget(); l=QVBoxLayout(w); l.setContentsMargins(30,26,30,26); l.setSpacing(16)
        t=QLabel(title); t.setObjectName("title"); l.addWidget(t)
        s=QLabel(subtitle); s.setObjectName("muted"); l.addWidget(s)
        return w,l

    def _home_page(self):
        w,l=self._page("Прогнозирование выручки","Исследовательское desktop-приложение для финансовых показателей организаций.")
        box=QGroupBox("Что реализовано вручную"); bl=QVBoxLayout(box)
        bl.addWidget(QLabel("• Add-Del: ручной жадный отбор признаков с добавлением и удалением; итоговая Ridge-регрессия"))
        bl.addWidget(QLabel("• Genetic Programming: деревья формул, турнирный отбор, скрещивание, мутация и элитизм"))
        bl.addWidget(QLabel("• Elastic Net: ручной координатный спуск с L1- и L2-регуляризацией"))
        bl.addWidget(QLabel("• Ridge Regression: дополнительная базовая модель для контроля качества"))
        bl.addWidget(QLabel("• Предобработка: медианная импутация, signed-log и стандартизация"))
        l.addWidget(box)
        self.data_status=QLabel("Данные ещё не загружены")
        l.addWidget(self.data_status)
        row=QHBoxLayout()
        load=QPushButton("Загрузить train / validation / test"); load.clicked.connect(self.load_data)
        row.addWidget(load); l.addLayout(row)
        note=QLabel("Обучение: показатели предыдущего года → выручка следующего года. Ручной прогноз переносит эту зависимость на выбранный будущий период.")
        note.setWordWrap(True); note.setObjectName("muted"); l.addWidget(note)
        l.addStretch()
        return w

    def _train_page(self):
        w,l=self._page("Обучение моделей","Обучение выполняется в отдельном потоке — окно остаётся отзывчивым.")
        form=QGroupBox("Параметры обучения"); f=QFormLayout(form)
        self.alg=QComboBox(); self.alg.addItems(["Add-Del + Ridge (ручные)", "Genetic Programming (ручной)", "Elastic Net (ручной)", "Ridge Regression (базовая)"]); self.alg.setCurrentIndex(2)
        self.sample=QSpinBox(); self.sample.setRange(1000,1100000); self.sample.setValue(1043370); self.sample.setSingleStep(25000)
        self.sample.setToolTip("Рекомендуемое значение: 1 043 370 строк — полный train в текущем разбиении. Если строк меньше, приложение использует доступные.")
        self.alpha=QDoubleSpinBox(); self.alpha.setRange(0.0001,1000); self.alpha.setValue(0.5); self.alpha.setDecimals(4)
        self.epochs=QSpinBox(); self.epochs.setRange(100,10000); self.epochs.setValue(1200); self.epochs.setSingleStep(100)
        self.pop=QSpinBox(); self.pop.setRange(20,500); self.pop.setValue(180)
        self.gens=QSpinBox(); self.gens.setRange(2,200); self.gens.setValue(50)
        self.depth=QSpinBox(); self.depth.setRange(2,9); self.depth.setValue(4)
        self.en_alpha=QDoubleSpinBox(); self.en_alpha.setRange(0.0001,10); self.en_alpha.setDecimals(4); self.en_alpha.setValue(0.03)
        self.l1_ratio=QDoubleSpinBox(); self.l1_ratio.setRange(0.0,1.0); self.l1_ratio.setSingleStep(0.05); self.l1_ratio.setValue(0.20)
        self.max_features=QSpinBox(); self.max_features.setRange(1,len(FEATURES)); self.max_features.setValue(6)
        f.addRow("Алгоритм",self.alg); f.addRow("Максимум строк train (1 043 370 — вся выборка)",self.sample)
        f.addRow("Ridge / Add-Del alpha",self.alpha); f.addRow("Итерации регрессии",self.epochs)
        f.addRow("Elastic Net alpha",self.en_alpha); f.addRow("Elastic Net l1_ratio",self.l1_ratio)
        f.addRow("Add-Del максимум признаков",self.max_features)
        f.addRow("GP размер популяции",self.pop); f.addRow("GP поколения",self.gens); f.addRow("GP глубина дерева",self.depth)
        l.addWidget(form)
        profile_note = QLabel("Стартовый профиль: Elastic Net (alpha = 0.03; l1_ratio = 0.20), полный train (1 043 370 строк). Для сравнения сохранены подобранные параметры Add-Del (6 признаков) и GP (популяция 180, 50 поколений, глубина 4).")
        profile_note.setWordWrap(True); profile_note.setObjectName("muted"); l.addWidget(profile_note)
        note = QLabel("Add-Del выбирает признаки на внутренней подвыборке до 5 000 строк, затем Ridge обучается на заданном объёме train. GP оценивает приспособленность на фиксированной подвыборке до 2 500 строк. Validation и Test используются полностью.")
        note.setWordWrap(True); note.setObjectName("muted"); l.addWidget(note)
        self.train_btn=QPushButton("Обучить / переобучить выбранную модель"); self.train_btn.clicked.connect(self.start_training); l.addWidget(self.train_btn)
        self.progress=QProgressBar(); l.addWidget(self.progress)
        self.train_log=QTextEdit(); self.train_log.setReadOnly(True); l.addWidget(self.train_log,1)
        return w

    def _forecast_page(self):
        w,l=self._page("Ручной прогноз","Введите финансовые показатели организации за последний доступный год.")
        self.model_choice=QComboBox(); self.model_choice.addItems(["Add-Del + Ridge","Genetic Programming","Elastic Net","Ridge Regression"])
        self.forecast_kinds=["adddel","gp","elasticnet","ridge"]
        l.addWidget(QLabel("Модель")); l.addWidget(self.model_choice)

        scroll_content = QWidget()
        content_layout = QVBoxLayout(scroll_content)
        content_layout.setContentsMargins(4, 4, 4, 4)
        content_layout.setSpacing(12)
        self.inputs = {}

        for group_name in FEATURE_GROUPS:
            group_box = QGroupBox(group_name)
            group_form = QFormLayout(group_box)
            for feature in FEATURES:
                info = FEATURE_INFO[feature]
                if info["group"] != group_name:
                    continue
                title = QLabel(
                    f"<b>{info['name']}</b><br>"
                    f"<span style='color:#cbd5e1'>{feature}</span>"
                )
                title.setMinimumWidth(300)
                title.setToolTip(info["description"])
                spin = QDoubleSpinBox()
                spin.setRange(-1e12, 1e12)
                spin.setDecimals(2)
                spin.setMaximumWidth(280)
                spin.setValue(0.0)
                spin.setToolTip(info["description"] + "\nКод исходного признака: " + feature)
                self.inputs[feature] = spin
                group_form.addRow(title, spin)
            content_layout.addWidget(group_box)

        help_text = QLabel(
            "Заполняйте значения в тех же единицах измерения, что и исходный датасет. "
            "Не переводите рубли в тысячи рублей или обратно без соответствующего пересчёта."
        )
        help_text.setWordWrap(True)
        help_text.setObjectName("muted")
        content_layout.addWidget(help_text)
        content_layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(scroll_content)
        l.addWidget(scroll, 1)

        btn=QPushButton("Рассчитать прогноз")
        btn.clicked.connect(self.predict_manual)
        l.addWidget(btn)
        self.forecast_result=QLabel("Результат появится здесь")
        self.forecast_result.setWordWrap(True)
        self.forecast_result.setStyleSheet("font-size:18pt;font-weight:700;color:#77b7ff;")
        l.addWidget(self.forecast_result)
        return w

    def _compare_page(self):
        w,l=self._page("Сравнение качества","Сравниваются три основных метода исследования и базовая Ridge-модель.")
        self.table=QTableWidget(0,7); self.table.setHorizontalHeaderLabels(["Метод","Val MAE","Val RMSE","Val R²","Test MAE","Test RMSE","Test R²"])
        self.table.horizontalHeader().setStretchLastSection(True); l.addWidget(self.table)
        tabs=QTabWidget()
        self.metric_canvas=FigureCanvas(Figure(figsize=(8,3))); tabs.addTab(self.metric_canvas,"Метрики")
        self.scatter_canvas=FigureCanvas(Figure(figsize=(8,3))); tabs.addTab(self.scatter_canvas,"Факт / прогноз")
        self.history_canvas=FigureCanvas(Figure(figsize=(8,3))); tabs.addTab(self.history_canvas,"История обучения")
        l.addWidget(tabs,1)
        row=QHBoxLayout(); export=QPushButton("Экспорт CSV"); export.clicked.connect(self.export_results); row.addWidget(export); l.addLayout(row)
        return w

    def _analysis_page(self):
        w,l=self._page(
            "Анализ ошибок",
            "Диагностика прогноза на validation: график остатков, распределение ошибок и качество по группам выручки."
        )
        row=QHBoxLayout()
        row.addWidget(QLabel("Модель для анализа:"))
        self.analysis_model=QComboBox()
        self.analysis_model.currentIndexChanged.connect(self.draw_error_analysis)
        row.addWidget(self.analysis_model,1)
        l.addLayout(row)

        self.error_canvas=FigureCanvas(Figure(figsize=(10,6.8)))
        l.addWidget(self.error_canvas,1)
        self.group_table=QTableWidget(0,6)
        self.group_table.setHorizontalHeaderLabels([
            "Масштаб выручки", "Наблюдений", "MAE", "Медиана |ошибки|",
            "Медиана относит. ошибки", "Ошибка ≤ 20%"
        ])
        self.group_table.horizontalHeader().setStretchLastSection(True)
        self.group_table.verticalHeader().setVisible(False)
        self.group_table.setMaximumHeight(155)
        l.addWidget(self.group_table)
        self.analysis_note=QLabel(
            "После обучения здесь появится диагностика. Группы формируются по тертилям фактической выручки "
            "в диагностической выборке validation."
        )
        self.analysis_note.setWordWrap(True)
        self.analysis_note.setObjectName("muted")
        l.addWidget(self.analysis_note)
        return w

    def draw_error_analysis(self):
        if not hasattr(self,"error_canvas"):
            return
        fig=self.error_canvas.figure
        fig.clear()
        if not self.analysis_model.count():
            ax=fig.add_subplot(111)
            ax.text(.5,.5,"Сначала обучите хотя бы одну модель",ha="center",va="center",transform=ax.transAxes)
            ax.set_axis_off()
            self.error_canvas.draw()
            return

        kind=self.analysis_model.currentData()
        result=self.results.get(kind,{})
        actual=np.asarray(result.get("actual_sample",[]),dtype=float)
        predicted=np.asarray(result.get("predicted_sample",[]),dtype=float)
        valid=np.isfinite(actual) & np.isfinite(predicted)
        actual=actual[valid]
        predicted=predicted[valid]
        if not len(actual):
            ax=fig.add_subplot(111)
            ax.text(.5,.5,"Нет диагностических прогнозов",ha="center",va="center",transform=ax.transAxes)
            ax.set_axis_off()
            self.error_canvas.draw()
            return

        residual=predicted-actual
        axes=fig.subplots(3,2)
        axes[0,0].scatter(predicted, residual, s=10, alpha=.3)
        axes[0,0].axhline(0,linestyle="--",linewidth=1)
        axes[0,0].set_title("Остатки относительно прогноза")
        axes[0,0].set_xlabel("Предсказанная выручка")
        axes[0,0].set_ylabel("Прогноз − факт")
        axes[0,0].ticklabel_format(style="plain",axis="both",useOffset=False)
        axes[0,0].grid(alpha=.2)

        axes[0,1].hist(residual,bins=40)
        axes[0,1].axvline(0,linestyle="--",linewidth=1)
        axes[0,1].set_title("Распределение остатков")
        axes[0,1].set_xlabel("Прогноз − факт")
        axes[0,1].set_ylabel("Количество наблюдений")
        axes[0,1].grid(axis="y",alpha=.2)

        q1,q2=np.quantile(actual,[1/3,2/3])
        masks=[actual<=q1,(actual>q1)&(actual<=q2),actual>q2]
        labels=["Низкая","Средняя","Высокая"]
        group_mae=[]
        group_counts=[]
        group_stats=[]
        group_median_relative=[]
        for mask in masks:
            count=int(mask.sum())
            group_counts.append(count)
            abs_errors=np.abs(residual[mask])
            mae=float(np.mean(abs_errors)) if count else 0.0
            median_ae=float(np.median(abs_errors)) if count else 0.0
            group_mae.append(mae)
            group_nonzero=np.abs(actual[mask]) > 1e-12
            group_relative=(abs_errors[group_nonzero] / np.abs(actual[mask][group_nonzero]) * 100)
            median_relative=float(np.median(group_relative)) if len(group_relative) else float("nan")
            within_20=float(np.mean(group_relative <= 20) * 100) if len(group_relative) else float("nan")
            group_median_relative.append(median_relative)
            group_stats.append((count,mae,median_ae,median_relative,within_20))
        axes[1,0].bar(labels,group_mae)
        axes[1,0].set_title("MAE по масштабу выручки")
        axes[1,0].set_ylabel("MAE")
        axes[1,0].ticklabel_format(style="plain",axis="y",useOffset=False)
        axes[1,0].grid(axis="y",alpha=.2)
        for i,(value,count) in enumerate(zip(group_mae,group_counts)):
            axes[1,0].text(i,value,f"{value:,.0f}\\n(n={count})",ha="center",va="bottom",fontsize=8)

        # При нулевой фактической выручке относительная ошибка не определена.
        nonzero_actual = np.abs(actual) > 1e-12
        relative_error = np.abs(residual[nonzero_actual]) / np.abs(actual[nonzero_actual]) * 100
        thresholds = [10, 20, 50]
        shares = [
            float(np.mean(relative_error <= threshold) * 100)
            for threshold in thresholds
        ] if len(relative_error) else [0.0, 0.0, 0.0]
        axes[1,1].bar(["≤ 10%","≤ 20%","≤ 50%"],shares)
        axes[1,1].set_ylim(0,100)
        axes[1,1].set_title("Доля прогнозов с относительной ошибкой")
        axes[1,1].set_ylabel("Объекты, %")
        axes[1,1].grid(axis="y",alpha=.2)
        for i,value in enumerate(shares):
            axes[1,1].text(i,value+1,f"{value:.1f}%",ha="center",va="bottom",fontsize=9)

        axes[2,0].bar(labels,group_median_relative)
        axes[2,0].set_title("Медианная относительная ошибка по группам")
        axes[2,0].set_ylabel("Абсолютная ошибка, % от факта")
        axes[2,0].grid(axis="y",alpha=.2)
        for i,value in enumerate(group_median_relative):
            if np.isfinite(value):
                axes[2,0].text(i,value,f"{value:.1f}%",ha="center",va="bottom",fontsize=9)
        axes[2,1].axis("off")

        fig.tight_layout()
        self.error_canvas.draw()

        self.group_table.setRowCount(0)
        for label, (count, mae, median_ae, median_relative, within_20) in zip(labels, group_stats):
            row=self.group_table.rowCount()
            self.group_table.insertRow(row)
            values=[
                label,
                f"{count:,}",
                f"{mae:,.2f}",
                f"{median_ae:,.2f}",
                f"{median_relative:.1f}%" if np.isfinite(median_relative) else "н/д",
                f"{within_20:.1f}%" if np.isfinite(within_20) else "н/д",
            ]
            for column,value in enumerate(values):
                self.group_table.setItem(row,column,QTableWidgetItem(value))

        excluded_zero = int((~nonzero_actual).sum())
        self.analysis_note.setText(
            f"Показано наблюдений: {len(actual):,}. Остаток = прогноз − факт. "
            f"Средний остаток: {np.mean(residual):,.2f}; медиана абсолютной ошибки: "
            f"{np.median(np.abs(residual)):,.2f}. Группы выручки разбиты по 33-м и 67-м процентилям "
            "диагностической выборки validation. "
            f"Относительная точность рассчитана для {len(relative_error):,} объектов; "
            f"исключено объектов с нулевой фактической выручкой: {excluded_zero}. "
            "Показатели ≤ 10%, ≤ 20% и ≤ 50% — доля объектов, у которых абсолютная относительная ошибка "
            "не превышает соответствующий порог. Медианная относительная ошибка по группам рассчитывается "
            "как медиана абсолютной ошибки, делённой на модуль фактической выручки; нулевые значения "
            "исключаются. Диагностика использует выборку до 1 200 объектов."
        )

    def show_page(self,key): self.stack.setCurrentWidget(self.pages[key])

    def restore_saved_models(self):
        """Загружает модели и сохранённые результаты без повторного обучения."""
        legacy = []
        loaded = []
        for kind in ("adddel", "gp", "elasticnet", "ridge"):
            path = MODEL_DIR / f"manual_{kind}.pkl"
            if not path.exists():
                continue
            try:
                loaded_kind, pre, model, features = load_model(path)
                self.models[kind] = str(path)
                self.loaded_models[kind] = (pre, model, features)
                metadata = load_model_metadata(path)
                if metadata and all(key in metadata for key in ("validation", "test", "actual_sample", "predicted_sample")):
                    self.results[kind] = {
                        "algorithm": loaded_kind, **metadata, "model_path": str(path)
                    }
                else:
                    legacy.append((kind, pre, model, features, path))
                loaded.append(kind)
            except Exception as exc:
                self.train_log.append(f"Не удалось загрузить {path.name}: {type(exc).__name__}: {exc}")

        # Старые .pkl содержат сами модели, но ещё не содержат метрики и графики.
        # В таком случае оцениваем готовую модель на сохранённых split-файлах — без fit().
        if legacy:
            try:
                if self.splits is None:
                    self.splits = load_splits()
                Xv, yv = arrays(self.splits["validation"])
                Xt, yt = arrays(self.splits["test"])
                chart_idx = np.random.default_rng(7).choice(len(yv), min(1200, len(yv)), replace=False)
                for kind, pre, model, features, path in legacy:
                    indices = [FEATURES.index(feature) for feature in features]
                    val_prediction = inverse_signed_log(
                        model.predict_transformed(pre.transform(Xv[:, indices]))
                    )
                    test_prediction = inverse_signed_log(
                        model.predict_transformed(pre.transform(Xt[:, indices]))
                    )
                    if kind == "gp":
                        reported_features = [FEATURES[i] for i in model.used_feature_indices()]
                        formula = model.formula(FEATURES)
                        history = getattr(model, "history", [])
                    else:
                        reported_features = list(features)
                        formula = "Ridge + Add-Del: " + ", ".join(features) if kind == "adddel" else None
                        history = getattr(model, "loss_history", [])
                    metadata = {
                        "validation": metrics(yv, val_prediction),
                        "test": metrics(yt, test_prediction),
                        "formula": formula,
                        "history": history,
                        "features": reported_features,
                        "input_features": list(features),
                        "actual_sample": yv[chart_idx].tolist(),
                        "predicted_sample": val_prediction[chart_idx].tolist(),
                    }
                    # Однократно дополняем старый файл метаданными, не переобучая модель.
                    save_model(path, kind, pre, model, features, metadata=metadata)
                    self.results[kind] = {
                        "algorithm": kind, **metadata, "model_path": str(path)
                    }
            except Exception as exc:
                self.train_log.append(
                    "Сохранённые модели загружены для прогноза, но восстановить старые метрики не удалось. "
                    f"Причина: {type(exc).__name__}: {exc}"
                )

        if loaded:
            names = {"adddel": "Add-Del + Ridge", "gp": "Genetic Programming",
                     "elasticnet": "Elastic Net", "ridge": "Ridge"}
            self.train_log.append("Автоматически загружены сохранённые модели: " +
                                  ", ".join(names[k] for k in loaded) + ". Повторное обучение не требуется.")
            self.data_status.setText(
                "Сохранённые модели загружены: " + ", ".join(names[k] for k in loaded)
            )
            if self.results:
                self.refresh_table()
        else:
            self.data_status.setText("Сохранённых моделей пока нет — обучите первую модель.")

    def load_data(self):
        try:
            self.splits=load_splits()
            self.data_status.setText("Данные загружены: " + ", ".join(f"{k}: {len(v):,} строк" for k,v in self.splits.items()))
            QMessageBox.information(self,"Данные","Выборки успешно загружены.")
        except Exception as e:
            QMessageBox.critical(self,"Ошибка загрузки",str(e))

    def start_training(self):
        if self.splits is None:
            self.load_data()
            if self.splits is None: return
        algorithm={0:"adddel",1:"gp",2:"elasticnet",3:"ridge"}[self.alg.currentIndex()]
        params={"sample_size":self.sample.value(),"alpha":self.alpha.value(),"epochs":self.epochs.value(),
                "en_alpha":self.en_alpha.value(),"l1_ratio":self.l1_ratio.value(),"max_features":self.max_features.value(),
                "population_size":self.pop.value(),"generations":self.gens.value(),"max_depth":self.depth.value(),"seed":42}
        self.train_btn.setEnabled(False); self.progress.setValue(0); self.train_log.clear()
        self.worker=TrainingWorker(self.splits,algorithm,params)
        self.worker.progress.connect(self.on_progress); self.worker.completed.connect(self.on_completed)
        self.worker.failed.connect(self.on_failed); self.worker.start()

    def on_progress(self,value,message):
        self.progress.setValue(value); self.train_log.append(message)

    def on_completed(self,result):
        self.train_btn.setEnabled(True); self.progress.setValue(100)
        kind=result["algorithm"]; self.results[kind]=result
        self.models[kind]=result["model_path"]
        try:
            _, pre, model, features = load_model(result["model_path"])
            self.loaded_models[kind] = (pre, model, features)
        except Exception as exc:
            self.train_log.append(f"Предупреждение: модель сохранена, но не загружена в память: {exc}")
        self.train_log.append(f"\nГотово. Файл модели: {result['model_path']}")
        self.train_log.append(f"Validation: {result['validation']}")
        self.train_log.append(f"Test: {result['test']}")
        if result.get("formula"):
            self.train_log.append(
                "Формула GP (в пространстве преобразованных признаков и signed-log целевой переменной): "
                + result["formula"]
            )
        if result.get("features"):
            pretty = [
                f"{FEATURE_INFO.get(code, {}).get('name', code)} ({code})"
                for code in result["features"]
            ]
            self.train_log.append("Фактически используемые признаки: " + "; ".join(pretty))
        self.refresh_table()
        if result.get("test", {}).get("R2", 0) < 0:
            QMessageBox.warning(
                self, "Низкое качество модели",
                "У модели отрицательный R² на Test. На этой выборке она уступает простому прогнозу средним значением. "
                "Не рекомендуется использовать её как основную модель прогноза."
            )
        else:
            QMessageBox.information(self,"Обучение завершено","Модель обучена и сохранена.")

    def on_failed(self,message):
        self.train_btn.setEnabled(True); self.train_log.append("ОШИБКА: "+message)
        QMessageBox.critical(self,"Ошибка обучения",message)

    def refresh_table(self):
        labels={"adddel":"Add-Del + Ridge","gp":"Genetic Programming","elasticnet":"Elastic Net","ridge":"Ridge (baseline)"}
        self.table.setRowCount(0)
        for kind,res in self.results.items():
            row=self.table.rowCount(); self.table.insertRow(row)
            vals=[labels.get(kind,kind)]+[f"{res['validation'][m]:,.3f}" for m in ("MAE","RMSE","R2")]+[f"{res['test'][m]:,.3f}" for m in ("MAE","RMSE","R2")]
            for c,v in enumerate(vals): self.table.setItem(row,c,QTableWidgetItem(v))
        current=self.analysis_model.currentData() if hasattr(self,"analysis_model") else None
        self.analysis_model.blockSignals(True)
        self.analysis_model.clear()
        labels={"adddel":"Add-Del + Ridge","gp":"Genetic Programming","elasticnet":"Elastic Net","ridge":"Ridge Regression"}
        for kind in self.results:
            self.analysis_model.addItem(labels.get(kind,kind),kind)
        if current in self.results:
            self.analysis_model.setCurrentIndex(self.analysis_model.findData(current))
        if "elasticnet" in self.results and not getattr(self, "_analysis_default_set", False):
            self.analysis_model.setCurrentIndex(self.analysis_model.findData("elasticnet"))
            self._analysis_default_set = True
        self.analysis_model.blockSignals(False)
        self.draw_charts()
        self.draw_error_analysis()

    def draw_charts(self):
        if not hasattr(self,"metric_canvas"): return
        names={"adddel":"Add-Del","gp":"GP","elasticnet":"Elastic Net","ridge":"Ridge"}
        fig=self.metric_canvas.figure; fig.clear(); ax=fig.add_subplot(111)
        keys=list(self.results); x=np.arange(len(keys)); width=0.25
        for i,metric in enumerate(("MAE","RMSE")):
            vals=[max(self.results[k]["validation"][metric],1e-9) for k in keys]
            ax.bar(x+(i-0.5)*width, vals, width, label=f"Validation {metric}")
        ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([names.get(k,k) for k in keys],rotation=12); ax.set_title("MAE и RMSE на validation (логарифмическая шкала)"); ax.legend(); ax.grid(axis="y",alpha=.2)
        ax2=ax.twinx(); r2=[self.results[k]["validation"]["R2"] for k in keys]; ax2.plot(x,r2,marker="o",linestyle="--",label="Validation R²"); ax2.set_ylabel("R²"); ax2.legend(loc="upper right"); fig.tight_layout(); self.metric_canvas.draw()
        fig=self.scatter_canvas.figure; fig.clear(); ax=fig.add_subplot(111)
        for k in keys:
            r=self.results[k]; ax.scatter(r.get("actual_sample",[]),r.get("predicted_sample",[]),s=9,alpha=.35,label=names.get(k,k))
        ax.set_xlabel("Фактическая выручка"); ax.set_ylabel("Предсказанная выручка"); ax.set_title("Фактические и предсказанные значения (validation)"); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); self.scatter_canvas.draw()
        # Истории разных алгоритмов имеют разные функции качества и шкалы.
        # Поэтому отображаем их на отдельных осях, не сравнивая значения напрямую.
        fig=self.history_canvas.figure; fig.clear()
        plot_specs = [
            ("adddel", "Add-Del: MAE отбора (signed-log)", "mae"),
            ("gp", "GP: fitness", "best_fitness"),
            ("elasticnet", "Elastic Net: функция потерь", "loss"),
            ("ridge", "Ridge: функция потерь", "loss"),
        ]
        for i, (kind, title, field) in enumerate(plot_specs, start=1):
            ax=fig.add_subplot(2, 2, i)
            result=self.results.get(kind)
            if result:
                hist=result.get("history", [])
                if kind in ("adddel", "gp"):
                    vals=[h.get(field) for h in hist if isinstance(h,dict) and field in h]
                else:
                    vals=[v for v in hist if isinstance(v,(int,float))]
                if vals:
                    ax.plot(range(1,len(vals)+1), vals, marker=".", linewidth=1.5)
                else:
                    ax.text(.5,.5,"Нет истории",ha="center",va="center",transform=ax.transAxes)
            else:
                ax.text(.5,.5,"Модель ещё не обучена",ha="center",va="center",transform=ax.transAxes)
            ax.set_title(title)
            ax.set_xlabel("Шаг / поколение")
            ax.set_ylabel("Значение функции")
            ax.grid(alpha=.2)
        fig.tight_layout(); self.history_canvas.draw()

    def predict_manual(self):
        kind=self.forecast_kinds[self.model_choice.currentIndex()]
        path=MODEL_DIR/f"manual_{kind}.pkl"
        if not path.exists():
            QMessageBox.warning(self,"Нет модели","Сначала обучите выбранную модель на странице «Обучение моделей»."); return
        try:
            if kind in self.loaded_models:
                pre,model,features=self.loaded_models[kind]
            else:
                loaded_kind,pre,model,features=load_model(path)
                self.loaded_models[kind]=(pre,model,features)
            x=np.array([[self.inputs[f].value() for f in features]],dtype=float)
            xp=pre.transform(x)
            pred=float(inverse_signed_log(model.predict_transformed(xp))[0])
            self.forecast_result.setText(
            f"Прогноз выручки: {pred:,.2f}\n"
            "Оценка модели не является гарантией фактической выручки."
        )
        except Exception as e:
            QMessageBox.critical(self,"Ошибка прогноза",str(e))

    def export_results(self):
        if not self.results:
            QMessageBox.information(self,"Нет результатов","Сначала обучите хотя бы одну модель."); return
        path,_=QFileDialog.getSaveFileName(self,"Сохранить сравнение",str(RESULTS_DIR/"model_comparison.csv"),"CSV (*.csv)")
        if not path: return
        import pandas as pd
        rows=[]
        for kind,r in self.results.items():
            rows.append({"model":kind,**{f"validation_{k}":v for k,v in r["validation"].items()},
                         **{f"test_{k}":v for k,v in r["test"].items()}})
        pd.DataFrame(rows).to_csv(path,index=False,encoding="utf-8-sig")
        QMessageBox.information(self,"Экспорт","CSV сохранён.")

def main():
    app=QApplication(sys.argv); app.setStyleSheet(STYLE)
    win=MainWindow(); win.show()
    sys.exit(app.exec())

if __name__=="__main__": main()
