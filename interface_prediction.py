# =============================================================================
# INTERFACE PyQt5 — Prédiction Dose Coagulant AL2SO4
# Modèle XGBoost + Filtrage Ondelettes db4
# Couleurs : #2B4DB0 | #6080C8 | #F5C98A | #E87830
# Animations : fade-in, count-up, pulse, loading dots, shapes décoratives
# =============================================================================
import sys, os, warnings
warnings.filterwarnings('ignore')
import pandas as pd, numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QLineEdit, QPushButton, QTableWidget,
    QTableWidgetItem, QHeaderView, QFrame, QMessageBox, QSpinBox,
    QGraphicsDropShadowEffect, QProgressBar, QSizePolicy)
from PyQt5.QtCore import (Qt, QThread, pyqtSignal, QPropertyAnimation,
                           QEasingCurve, QTimer, QRect)
from PyQt5.QtGui import (QFont, QColor, QLinearGradient, QPalette,
                          QPainter, QPen, QPainterPath)

# ── Constantes ────────────────────────────────────────────────────────────────
FICHIER_FILTRE = "SIDI KHELIFA DATA_FILTREE.xlsx"
CIBLE          = 'AL2SO4'
GRAINE         = 42
VARS_MODELE    = ['pH_filtre', 'TE_filtre', 'SC_filtre', 'TUR_filtre', 'DO_filtre']
DOSSIER        = "resultats_modele"
HISTORIQUE_XLS = os.path.join(DOSSIER, "historique_predictions.xlsx")
os.makedirs(DOSSIER, exist_ok=True)

# ── Palette de couleurs ───────────────────────────────────────────────────────
C1 = "#2B4DB0"   # bleu foncé  — primary
C2 = "#6080C8"   # bleu moyen  — secondary
C3 = "#F5C98A"   # pêche       — warm accent
C4 = "#E87830"   # orange      — CTA
CW = "#FFFFFF"   # blanc
CF = "#F0F4FF"   # fond très clair
CT = "#1A2A5E"   # texte sombre
CM = "#8090B0"   # texte muet
CB = "#DCE4F5"   # bordure
CG = "#27AE60"   # vert succès
CE = "#C0392B"   # rouge erreur

# ── Feuille de style globale ──────────────────────────────────────────────────
STYLE = f"""
QMainWindow, QWidget {{
    background-color: {CF};
    font-family: 'Segoe UI', 'Arial', sans-serif;
    color: {CT};
}}
QLineEdit, QSpinBox {{
    background: {C4};
    border: 1.5px solid {CB};
    border-radius: 8px;
    padding: 10px 13px;
    font-size: 13px;
    color: {CT};
    selection-background-color: {C2};
    selection-color: white;
}}
QLineEdit:focus, QSpinBox:focus {{
    border: 2px solid {C1};
    background: {CW};
}}
QLineEdit:hover, QSpinBox:hover {{
    border-color: {C2};
}}
QSpinBox::up-button, QSpinBox::down-button {{
    width: 22px; border-left: 1px solid {C4};
}}
QPushButton#btn_pred {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
        stop:0 {C4}, stop:1 #D06020);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 13px 28px;
    font-size: 14px;
    font-weight: bold;
    letter-spacing: 0.5px;
}}
QPushButton#btn_pred:hover {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
        stop:0 #D06020, stop:1 {C4});
}}
QPushButton#btn_pred:pressed {{ background: #A04010; }}
QPushButton#btn_pred:disabled {{
    background: {C4}; color: {C4};
}}
QPushButton#btn_clear {{
    background: transparent;
    color: {C4};
    border: 1.5px solid {C4};
    border-radius: 10px;
    padding: 13px 20px;
    font-size: 13px;
}}
QPushButton#btn_clear:hover {{
    background: {C4}; border-color: {C4}; color: {C4};
}}
QTableWidget {{
    background: {C4};
    border: none;
    gridline-color: {CF};
    font-size: 12px;
    selection-background-color: #EEF2FF;
    selection-color: {CT};
    alternate-background-color: {CF};
}}
QHeaderView::section {{
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
        stop:0 {C1}, stop:1 #223898);
    color: white;
    font-weight: 600;
    padding: 10px 8px;
    border: none;
    font-size: 11px;
    letter-spacing: 0.3px;
}}
QTableWidget::item {{ padding: 8px 6px; border-bottom: 1px solid {CF}; }}
QScrollBar:vertical {{
    background: {C4}; width: 7px; border-radius: 4px; margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {CB}; border-radius: 4px; min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{ background: {C2}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QProgressBar {{
    border: none; border-radius: 4px;
    background: {CB}; text-align: center;
    font-size: 11px; color: {CT}; max-height: 7px;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
        stop:0 {C2}, stop:1 {C1});
    border-radius: 4px;
}}
"""


# ── Widget en-tête avec formes décoratives ────────────────────────────────────
class DecorativeHeader(QFrame):
    """En-tête personnalisé avec gradient + cercles décoratifs animés."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(84)
        self._angle = 0
        # Animation rotation douce pour les cercles
        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._tick_shape)
        self._anim_timer.start(50)

    def _tick_shape(self):
        self._angle = (self._angle + 1) % 360
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()

        # ── Gradient de fond ──────────────────────────────────────────────────
        grad = QLinearGradient(0, 0, w, 0)
        grad.setColorAt(0.0, QColor("#1E3A8A"))
        grad.setColorAt(0.4, QColor(C1))
        grad.setColorAt(1.0, QColor(C2))
        p.fillRect(self.rect(), grad)

        # ── Grandes formes circulaires (fond) ────────────────────────────────
        p.setPen(Qt.NoPen)

        # Cercle géant top-right
        p.setBrush(QColor(255, 255, 255, 12))
        p.drawEllipse(w - 140, -60, 200, 200)

        # Cercle moyen
        p.setBrush(QColor(255, 255, 255, 8))
        p.drawEllipse(w - 280, -20, 130, 130)

        # Cercle pêche (C3) gauche
        p.setBrush(QColor(245, 201, 138, 22))
        p.drawEllipse(-30, -30, 120, 120)

        # Petit accent orange animé (rotation douce)
        import math
        cx = w - 180
        cy = 15
        rx, ry = 28, 28
        angle_rad = math.radians(self._angle * 0.8)
        ox = cx + int(math.cos(angle_rad) * 18)
        oy = cy + int(math.sin(angle_rad) * 10)
        p.setBrush(QColor(232, 120, 48, 55))
        p.drawEllipse(ox, oy, rx, ry)

        # Petit cercle blanc inférieur gauche
        p.setBrush(QColor(255, 255, 255, 18))
        p.drawEllipse(60, h - 30, 50, 50)

        # ── Ligne décorative subtile ──────────────────────────────────────────
        pen = QPen(QColor(255, 255, 255, 18))
        pen.setWidth(1)
        p.setPen(pen)
        p.drawLine(0, h - 1, w, h - 1)

        # ── Texte ─────────────────────────────────────────────────────────────
        p.setPen(QColor("white"))
        f1 = QFont("Segoe UI", 17, QFont.Bold)
        p.setFont(f1)
        p.drawText(QRect(24, 10, w - 200, 42), Qt.AlignVCenter | Qt.AlignLeft,
                   "Prédiction Dose Coagulant  —  AL₂(SO₄)₃")

        f2 = QFont("Segoe UI", 10)
        p.setFont(f2)
        p.setPen(QColor(245, 201, 138, 220))
        p.drawText(QRect(24, 48, w - 200, 26), Qt.AlignVCenter | Qt.AlignLeft,
                   "Station Sidi Khelifa  ·  XGBoost + Ondelettes db4  ·  Base filtrée 2018-2019")

        # ── Badge droite ──────────────────────────────────────────────────────
        badge_rect = QRect(w - 130, 26, 110, 32)
        path = QPainterPath()
        path.addRoundedRect(badge_rect.x(), badge_rect.y(),
                            badge_rect.width(), badge_rect.height(), 10, 10)
        p.setBrush(QColor(255, 255, 255, 22))
        p.setPen(QColor(255, 255, 255, 50))
        p.drawPath(path)
        f3 = QFont("Segoe UI", 10, QFont.Bold)
        p.setFont(f3)
        p.setPen(QColor(255, 255, 255, 200))
        p.drawText(badge_rect, Qt.AlignCenter, "XGBoost  v2")

        p.end()


# ── Widget indicateur pulsant ─────────────────────────────────────────────────
class PulseDot(QLabel):
    """Pastille ronde animée (pulsation)."""

    def __init__(self, parent=None):
        super().__init__("●", parent)
        self.setFont(QFont("Segoe UI", 15))
        self._colors = [C4, C3, C4, C3]
        self._phase = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(600)
        self._apply()

    def _tick(self):
        self._phase = (self._phase + 1) % len(self._colors)
        self._apply()

    def _apply(self):
        self.setStyleSheet(f"color:{self._colors[self._phase]}; background:transparent;")

    def set_ready(self):
        self._timer.stop()
        self.setStyleSheet(f"color:{CG}; background:transparent;")
        self.setText("●")

    def set_error(self):
        self._timer.stop()
        self.setStyleSheet(f"color:{CE}; background:transparent;")


# ── Thread d'entraînement ─────────────────────────────────────────────────────
class TrainThread(QThread):
    fini   = pyqtSignal(object, list, object, float, float, float)
    erreur = pyqtSignal(str)

    def run(self):
        try:
            df = pd.read_excel(FICHIER_FILTRE, engine='openpyxl')
            df.columns = [c.strip() for c in df.columns]
            cols_lower = {c.lower(): c for c in df.columns}
            df['Date'] = pd.to_datetime(
                {'day': df[cols_lower['dd']], 'month': df[cols_lower['mm']],
                 'year': df[cols_lower['yy']]}, errors='coerce')

            VARS_F = [c for c in VARS_MODELE if c in df.columns]
            if not VARS_F:
                VARS_F = [c for c in
                          ['TUR_filtre','TE_filtre','pH_filtre','SC_filtre','DO_filtre']
                          if c in df.columns]

            for c in VARS_F + [CIBLE]:
                df[c] = pd.to_numeric(df[c], errors='coerce')
            df[VARS_F + [CIBLE]] = df[VARS_F + [CIBLE]].interpolate(
                method='linear', limit_direction='both')

            df['mois']       = df['Date'].dt.month
            df['jour_annee'] = df['Date'].dt.dayofyear
            df['saison'] = df['mois'].map(
                lambda m: 'Hiver' if m in [12,1,2] else
                          'Printemps' if m in [3,4,5] else
                          'Ete' if m in [6,7,8] else 'Automne')
            df['mois_sin'] = np.sin(2*np.pi*df['mois']/12)
            df['mois_cos'] = np.cos(2*np.pi*df['mois']/12)

            for v in VARS_F:
                for l in [1,2,3]:
                    df[f'{v}_lag{l}'] = df[v].shift(l)

            lag_cols = [f'{v}_lag{l}' for v in VARS_F for l in [1,2,3]]
            FEATURES = VARS_F + lag_cols + ['mois_sin','mois_cos','jour_annee']
            needed   = VARS_F + [CIBLE] + lag_cols + ['mois','jour_annee','mois_sin','mois_cos']
            df.dropna(subset=needed, inplace=True)
            df.reset_index(drop=True, inplace=True)

            X, y    = df[FEATURES].values, df[CIBLE].values
            saisons = df['saison'].values
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.30, random_state=GRAINE, stratify=saisons)
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_train, y_train, test_size=0.15, random_state=GRAINE)

            params = dict(n_estimators=1000, max_depth=5, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
                          reg_lambda=1.0, min_child_weight=3, gamma=0.1,
                          random_state=GRAINE, n_jobs=-1)
            modele = xgb.XGBRegressor(**params, early_stopping_rounds=50)
            modele.fit(X_tr, y_tr, eval_set=[(X_tr,y_tr),(X_val,y_val)], verbose=False)

            y_pred = modele.predict(X_test)
            r2   = r2_score(y_test, y_pred)
            rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
            mae  = float(mean_absolute_error(y_test, y_pred))

            derniers = df[VARS_F].iloc[-3:].values
            self.fini.emit(modele, FEATURES, derniers, r2, rmse, mae)

        except Exception as e:
            self.erreur.emit(str(e))


# ── Widget carte générique ────────────────────────────────────────────────────
def make_card(radius=13, border_color=CB):
    f = QFrame()
    f.setStyleSheet(f"""
        QFrame {{
            background: {CW};
            border-radius: {radius}px;
            border: 1.5px solid {border_color};
        }}
    """)
    sh = QGraphicsDropShadowEffect()
    sh.setBlurRadius(22)
    sh.setXOffset(0)
    sh.setYOffset(5)
    sh.setColor(QColor(43, 77, 176, 35))
    f.setGraphicsEffect(sh)
    return f


# ── Fenêtre principale ────────────────────────────────────────────────────────
class Interface(QMainWindow):
    def __init__(self):
        super().__init__()
        self.modele    = None
        self.features  = None
        self.derniers  = None
        self.vars_f    = None
        self.compteur  = 0

        # État animations
        self._dot_phase     = 0
        self._count_target  = 0.0
        self._count_step    = 0
        self._count_total   = 30

        self.setWindowTitle("Prédiction Dose Coagulant — Sidi Khelifa")
        self.setMinimumSize(1060, 680)
        self.setStyleSheet(STYLE)

        self._build_ui()

        # Timers
        self._dot_timer = QTimer(self)
        self._dot_timer.timeout.connect(self._tick_dots)
        self._dot_timer.start(450)

        self._count_timer = QTimer(self)
        self._count_timer.timeout.connect(self._tick_count)

        # Fade-in au démarrage
        self.setWindowOpacity(0.0)
        self._fade_anim = QPropertyAnimation(self, b"windowOpacity")
        self._fade_anim.setDuration(550)
        self._fade_anim.setStartValue(0.0)
        self._fade_anim.setEndValue(1.0)
        self._fade_anim.setEasingCurve(QEasingCurve.OutCubic)

        self.showMaximized()
        QTimer.singleShot(120, self._fade_anim.start)
        self._start_training()

    # ── Construction UI ───────────────────────────────────────────────────────
    def _build_ui(self):
        root = QWidget()
        root.setStyleSheet(f"background:{CF};")
        self.setCentralWidget(root)

        outer = QVBoxLayout(root)
        outer.setSpacing(0)
        outer.setContentsMargins(0, 0, 0, 0)

        # En-tête avec formes animées
        self.header = DecorativeHeader()
        outer.addWidget(self.header)

        # Corps
        body = QWidget()
        body.setStyleSheet(f"background:{CF};")
        body_lay = QHBoxLayout(body)
        body_lay.setSpacing(18)
        body_lay.setContentsMargins(22, 18, 22, 18)

        # ── Colonne gauche (fixe 420px) ──────────────────────────────────────
        left = QWidget()
        left.setFixedWidth(430)
        left_lay = QVBoxLayout(left)
        left_lay.setSpacing(14)
        left_lay.setContentsMargins(0, 0, 0, 0)

        left_lay.addWidget(self._build_status_card())
        left_lay.addWidget(self._build_input_card())
        left_lay.addWidget(self._build_result_card())
        left_lay.addStretch()

        # ── Colonne droite (stretch) ──────────────────────────────────────────
        right = QWidget()
        right_lay = QVBoxLayout(right)
        right_lay.setSpacing(0)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.addWidget(self._build_history_card())

        body_lay.addWidget(left)
        body_lay.addWidget(right, stretch=1)
        outer.addWidget(body, stretch=1)

    # ── Carte status ──────────────────────────────────────────────────────────
    def _build_status_card(self):
        card = make_card(radius=11, border_color=CB)
        lay  = QVBoxLayout(card)
        lay.setContentsMargins(16, 13, 16, 13)
        lay.setSpacing(7)

        row = QHBoxLayout()
        self.dot = PulseDot()
        self.lbl_status = QLabel("Entraînement du modèle XGBoost")
        self.lbl_status.setStyleSheet(f"color:{CM}; font-size:12px; background:transparent;")
        row.addWidget(self.dot)
        row.addWidget(self.lbl_status)
        row.addStretch()
        lay.addLayout(row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        lay.addWidget(self.progress)

        self.lbl_metrics = QLabel("")
        self.lbl_metrics.setStyleSheet(
            f"color:{C1}; font-size:11px; font-weight:600; background:transparent;")
        lay.addWidget(self.lbl_metrics)
        return card

    # ── Carte saisie ──────────────────────────────────────────────────────────
    def _build_input_card(self):
        card = make_card(radius=13, border_color=CB)
        lay  = QVBoxLayout(card)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(12)

        # Titre section
        t_row = QHBoxLayout()
        t_row.setSpacing(8)
        bar = QFrame()
        bar.setFixedSize(4, 20)
        bar.setStyleSheet(f"background:{C4}; border-radius:2px; border:none;")
        titre = QLabel("Paramètres d'Entrée")
        titre.setFont(QFont("Segoe UI", 12, QFont.Bold))
        titre.setStyleSheet(f"color:{CT}; background:transparent;")
        t_row.addWidget(bar)
        t_row.addWidget(titre)
        t_row.addStretch()
        lay.addLayout(t_row)

        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet(f"background:{CB}; border:none;")
        lay.addWidget(sep)

        # Grille des champs
        champs_def = [
            ("Turbidité",       "TUR", "NTU",   "ex: 12.5", 0, 0),
            ("Température",     "TE",  "°C",    "ex: 18.2", 0, 1),
            ("pH",              "pH",  "",      "ex: 7.4",  1, 0),
            ("Conductivité",    "SC",  "µS/cm", "ex: 380",  1, 1),
            ("Oxygène dissous", "DO",  "mg/L",  "ex: 8.1",  2, 0),
        ]
        self.champs = {}
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)

        for nom, cle, unite, ph, row_g, col_g in champs_def:
            unit_str = f" ({unite})" if unite else ""
            lbl = QLabel(f"{nom}{unit_str}")
            lbl.setFont(QFont("Segoe UI", 9, QFont.Bold))
            lbl.setStyleSheet(f"color:{CM}; background:transparent;")
            inp = QLineEdit()
            inp.setPlaceholderText(ph)
            inp.setFixedHeight(40)
            self.champs[cle] = inp
            grid.addWidget(lbl, row_g * 2, col_g)
            grid.addWidget(inp, row_g * 2 + 1, col_g)

        # Mois
        lbl_m = QLabel("Mois (1 – 12)")
        lbl_m.setFont(QFont("Segoe UI", 9, QFont.Bold))
        lbl_m.setStyleSheet(f"color:{CM}; background:transparent;")
        self.spin_mois = QSpinBox()
        self.spin_mois.setRange(1, 12)
        self.spin_mois.setValue(datetime.now().month)
        self.spin_mois.setFixedHeight(40)
        grid.addWidget(lbl_m,          4, 1)
        grid.addWidget(self.spin_mois, 5, 1)

        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)

        # Boutons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self.btn_pred = QPushButton("  Prédire la Dose")
        self.btn_pred.setObjectName("btn_pred")
        self.btn_pred.setFixedHeight(46)
        self.btn_pred.setEnabled(False)
        self.btn_pred.setCursor(Qt.PointingHandCursor)
        self.btn_pred.clicked.connect(self._predire)

        self.btn_clear = QPushButton("Effacer")
        self.btn_clear.setObjectName("btn_clear")
        self.btn_clear.setFixedHeight(46)
        self.btn_clear.setFixedWidth(100)
        self.btn_clear.setCursor(Qt.PointingHandCursor)
        self.btn_clear.clicked.connect(self._effacer)

        btn_row.addWidget(self.btn_pred, stretch=1)
        btn_row.addWidget(self.btn_clear)
        lay.addLayout(btn_row)
        return card

    # ── Carte résultat ────────────────────────────────────────────────────────
    def _build_result_card(self):
        self._res_card = make_card(radius=13, border_color=CB)
        lay = QVBoxLayout(self._res_card)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(8)

        # Titre
        t_row = QHBoxLayout()
        bar = QFrame()
        bar.setFixedSize(4, 20)
        bar.setStyleSheet(f"background:{C1}; border-radius:2px; border:none;")
        titre = QLabel("Résultat de la Prédiction")
        titre.setFont(QFont("Segoe UI", 12, QFont.Bold))
        titre.setStyleSheet(f"color:{CT}; background:transparent;")
        t_row.addWidget(bar)
        t_row.addWidget(titre)
        t_row.addStretch()
        lay.addLayout(t_row)

        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet(f"background:{CB}; border:none;")
        lay.addWidget(sep)

        # Zone de la dose (fond dégradé pêche)
        dose_frame = QFrame()
        dose_frame.setStyleSheet(f"""
            QFrame {{
                background: qlineargradient(x1:0,y1:0,x2:1,y2:1,
                    stop:0 #FFF3E0, stop:1 #FDE8C8);
                border-radius: 10px;
                border: 1px solid #F0C070;
            }}
        """)
        dose_lay = QVBoxLayout(dose_frame)
        dose_lay.setContentsMargins(12, 14, 12, 14)
        dose_lay.setSpacing(4)

        sub = QLabel("Dose AL₂(SO₄)₃ prédite")
        sub.setAlignment(Qt.AlignCenter)
        sub.setStyleSheet(f"color:{CM}; font-size:10px; font-weight:600; background:transparent;")
        dose_lay.addWidget(sub)

        self.lbl_dose = QLabel("—")
        self.lbl_dose.setFont(QFont("Segoe UI", 40, QFont.Bold))
        self.lbl_dose.setStyleSheet(
            f"color:{CB}; background:transparent; letter-spacing:-1px;")
        self.lbl_dose.setAlignment(Qt.AlignCenter)
        dose_lay.addWidget(self.lbl_dose)

        self.lbl_unit = QLabel("")
        self.lbl_unit.setAlignment(Qt.AlignCenter)
        self.lbl_unit.setStyleSheet(f"color:{CM}; font-size:11px; background:transparent;")
        dose_lay.addWidget(self.lbl_unit)

        lay.addWidget(dose_frame)

        # Badge saison
        self.lbl_badge = QLabel("")
        self.lbl_badge.setAlignment(Qt.AlignCenter)
        self.lbl_badge.setStyleSheet("background:transparent;")
        lay.addWidget(self.lbl_badge)

        return self._res_card

    # ── Carte historique ──────────────────────────────────────────────────────
    def _build_history_card(self):
        card = make_card(radius=13, border_color=CB)
        lay  = QVBoxLayout(card)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)

        # Titre
        t_row = QHBoxLayout()
        bar = QFrame()
        bar.setFixedSize(4, 20)
        bar.setStyleSheet(f"background:{CG}; border-radius:2px; border:none;")
        titre = QLabel("Historique des Prédictions")
        titre.setFont(QFont("Segoe UI", 12, QFont.Bold))
        titre.setStyleSheet(f"color:{CT}; background:transparent;")
        self.lbl_count = QLabel("Aucune prédiction")
        self.lbl_count.setStyleSheet(f"color:{CM}; font-size:11px; background:transparent;")
        t_row.addWidget(bar)
        t_row.addWidget(titre)
        t_row.addStretch()
        t_row.addWidget(self.lbl_count)
        lay.addLayout(t_row)

        save_lbl = QLabel("Sauvegarde automatique  ·  Excel")
        save_lbl.setStyleSheet(
            f"color:{CG}; font-size:10px; font-weight:600; background:transparent;")
        lay.addWidget(save_lbl)

        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet(f"background:{CB}; border:none;")
        lay.addWidget(sep)

        cols = ["N°", "Date / Heure", "TUR", "TE", "pH", "SC", "DO", "Mois", "Saison", "AL₂SO₄ (mg/L)"]
        self.table = QTableWidget(0, len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Interactive)
        self.table.setColumnWidth(1, 155)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setDefaultSectionSize(38)
        lay.addWidget(self.table)
        return card

    # ── Animations ────────────────────────────────────────────────────────────
    def _tick_dots(self):
        dots = ['', ' .', ' ..', ' ...'][self._dot_phase % 4]
        self.lbl_status.setText(f"Entraînement du modèle XGBoost{dots}")
        self._dot_phase += 1

    def _start_count(self, target):
        self._count_target = target
        self._count_step   = 0
        self._count_total  = 28
        if not self._count_timer.isActive():
            self._count_timer.start(16)

    def _tick_count(self):
        self._count_step += 1
        t     = self._count_step / self._count_total
        ease  = 1.0 - (1.0 - t) ** 3       # ease-out cubic
        value = self._count_target * ease
        self.lbl_dose.setText(f"{value:.2f}")
        if self._count_step >= self._count_total:
            self._count_timer.stop()
            self.lbl_dose.setText(f"{self._count_target:.2f}")

    # ── Logique modèle ────────────────────────────────────────────────────────
    def _start_training(self):
        self.thread = TrainThread()
        self.thread.fini.connect(self._on_model_ready)
        self.thread.erreur.connect(self._on_model_error)
        self.thread.start()

    def _on_model_ready(self, modele, features, derniers, r2, rmse, mae):
        self.modele   = modele
        self.features = features
        self.derniers = derniers
        self.vars_f   = [f for f in features
                         if ('_filtre' in f or f in ['TUR','TE','pH','SC','DO'])
                         and 'lag' not in f and 'mois' not in f and 'jour' not in f]

        self._dot_timer.stop()
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        self.dot.set_ready()
        self.lbl_status.setText("Modèle prêt  —  Saisissez les paramètres")
        self.lbl_status.setStyleSheet(
            f"color:{CG}; font-size:12px; font-weight:600; background:transparent;")
        self.lbl_metrics.setText(
            f"R² = {r2:.4f}     RMSE = {rmse:.4f} mg/L     MAE = {mae:.4f} mg/L")
        self.btn_pred.setEnabled(True)

    def _on_model_error(self, msg):
        self._dot_timer.stop()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.dot.set_error()
        self.lbl_status.setText(f"Erreur : {msg}")
        self.lbl_status.setStyleSheet(f"color:{CE}; font-size:12px; background:transparent;")

    # ── Prédiction ────────────────────────────────────────────────────────────
    def _predire(self):
        if self.modele is None:
            return
        try:
            vals = {}
            for cle, champ in self.champs.items():
                txt = champ.text().strip().replace(',', '.')
                if not txt:
                    champ.setStyleSheet(
                        f"border:2px solid {CE}; border-radius:8px; padding:10px 13px;")
                    raise ValueError(f"Le champ « {cle} » est vide.")
                champ.setStyleSheet("")
                vals[cle] = float(txt)

            mois     = self.spin_mois.value()
            mois_sin = np.sin(2*np.pi*mois/12)
            mois_cos = np.cos(2*np.pi*mois/12)
            jour     = datetime(datetime.now().year, mois, 15).timetuple().tm_yday

            mapping = {
                'pH_filtre': vals['pH'],   'TE_filtre': vals['TE'],
                'SC_filtre': vals['SC'],   'TUR_filtre': vals['TUR'],
                'DO_filtre': vals['DO'],
                'TUR': vals['TUR'], 'TE': vals['TE'],
                'pH': vals['pH'],   'SC': vals['SC'], 'DO': vals['DO'],
            }
            vec = [mapping.get(f, 0.0) for f in self.vars_f]
            for i, vf in enumerate(self.vars_f):
                for l in [1, 2, 3]:
                    try:
                        vec.append(float(self.derniers[-l, i]))
                    except Exception:
                        vec.append(mapping.get(vf, 0.0))
            vec += [mois_sin, mois_cos, float(jour)]

            dose = float(self.modele.predict(np.array(vec).reshape(1, -1))[0])

            saison = ('Hiver'    if mois in [12,1,2] else
                      'Printemps' if mois in [3,4,5] else
                      'Ete'       if mois in [6,7,8] else 'Automne')

            # Animation count-up
            self.lbl_dose.setStyleSheet(f"color:{C4}; background:transparent; letter-spacing:-1px;")
            self.lbl_unit.setText("mg/L")
            self._start_count(dose)

            # Bordure orange sur la carte résultat
            self._res_card.setStyleSheet(f"""
                QFrame {{
                    background: {CW};
                    border-radius: 13px;
                    border: 2px solid {C4};
                }}
            """)

            # Badge saison avec couleur
            BADGES = {
                'Hiver':     ('#DBEAFE', '#1E40AF'),
                'Printemps': ('#D1FAE5', '#065F46'),
                'Ete':       ('#FEF3C7', '#92400E'),
                'Automne':   ('#FFE4E6', '#9F1239'),
            }
            bg_s, fg_s = BADGES.get(saison, (CB, CT))
            self.lbl_badge.setText(saison)
            self.lbl_badge.setStyleSheet(f"""
                color:{fg_s}; background:{bg_s};
                border-radius:12px; padding:4px 18px;
                font-size:12px; font-weight:bold;
            """)

            # Ajout à la table
            self.compteur += 1
            heure = datetime.now().strftime('%d/%m/%Y  %H:%M:%S')
            n = self.table.rowCount()
            self.table.insertRow(n)
            row_data = [
                str(self.compteur), heure,
                f"{vals['TUR']:.2f}", f"{vals['TE']:.1f}",
                f"{vals['pH']:.2f}", f"{vals['SC']:.0f}",
                f"{vals['DO']:.2f}", str(mois), saison,
                f"{dose:.4f}"
            ]
            for col, txt in enumerate(row_data):
                item = QTableWidgetItem(txt)
                item.setTextAlignment(Qt.AlignCenter)
                if col == 9:
                    item.setForeground(QColor(C4))
                    item.setFont(QFont("Segoe UI", 11, QFont.Bold))
                if col == 8:
                    item.setForeground(QColor(C1))
                self.table.setItem(n, col, item)
            self.table.scrollToBottom()

            n_total = self.compteur
            self.lbl_count.setText(
                f"{n_total} prédiction{'s' if n_total > 1 else ''}")

            self._sauvegarder_excel(heure, vals, mois, saison, dose)

        except ValueError as e:
            QMessageBox.warning(self, "Saisie incorrecte", str(e))
        except Exception as e:
            QMessageBox.critical(self, "Erreur", f"{type(e).__name__}: {e}")

    def _sauvegarder_excel(self, heure, vals, mois, saison, dose):
        nouvelle = pd.DataFrame([{
            'N': self.compteur, 'Date_Heure': heure,
            'TUR (NTU)': vals['TUR'], 'TE (C)': vals['TE'],
            'pH': vals['pH'], 'SC (uS/cm)': vals['SC'],
            'DO (mg/L)': vals['DO'], 'Mois': mois,
            'Saison': saison, 'AL2SO4_Predit (mg/L)': round(dose, 4)
        }])
        if os.path.exists(HISTORIQUE_XLS):
            existant = pd.read_excel(HISTORIQUE_XLS, engine='openpyxl')
            df_out   = pd.concat([existant, nouvelle], ignore_index=True)
        else:
            df_out = nouvelle
        with pd.ExcelWriter(HISTORIQUE_XLS, engine='openpyxl') as w:
            df_out.to_excel(w, index=False, sheet_name='Historique')

    def _effacer(self):
        for champ in self.champs.values():
            champ.clear()
            champ.setStyleSheet("")
        self.lbl_dose.setText("—")
        self.lbl_dose.setStyleSheet(
            f"color:{CB}; background:transparent; letter-spacing:-1px;")
        self.lbl_unit.setText("")
        self.lbl_badge.setText("")
        self._res_card.setStyleSheet(f"""
            QFrame {{
                background: {CW};
                border-radius: 13px;
                border: 1.5px solid {CB};
            }}
        """)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    pal = app.palette()
    pal.setColor(QPalette.Window,        QColor(CF))
    pal.setColor(QPalette.WindowText,    QColor(CT))
    pal.setColor(QPalette.Base,          QColor(CW))
    pal.setColor(QPalette.AlternateBase, QColor(CF))
    pal.setColor(QPalette.Button,        QColor(CF))
    pal.setColor(QPalette.ButtonText,    QColor(CT))
    pal.setColor(QPalette.Highlight,     QColor(C1))
    pal.setColor(QPalette.HighlightedText, QColor("white"))
    app.setPalette(pal)

    win = Interface()
    sys.exit(app.exec_())
