"""Smart Traffic 6. Desktop dashboard for saved and new traffic analyses."""

from __future__ import annotations

import bisect
import json
import csv
import datetime as dt
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QProcess, QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QFont,
    QIcon,
    QImage,
    QKeySequence,
    QPageLayout,
    QPageSize,
    QPainter,
    QPdfWriter,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from smart_traffic import engine as eng
from smart_traffic import ocr as plate_ocr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BG = "#0A111B"
CARD = "#121E2D"
EDGE = "#26384B"
TEXT = "#F2F7FC"
DIM = "#A1B5CB"
TEAL = "#55E2C1"
BLUE = "#82B6FF"
GOLD = "#FFD17C"
RED = "#FF877E"
CYAN = "#53D9FB"
COLORS = [TEAL, BLUE, GOLD, "#CB9DFF", RED, "#8EE3FE"]
LEFT = Qt.AlignLeft | Qt.AlignVCenter
MID = Qt.AlignCenter
RIGHT = Qt.AlignRight | Qt.AlignVCenter
STYLE = """
QWidget { color:#eaf0f8; background:#0a111b; font-family:'Segoe UI','DejaVu Sans'; font-size:14px; }
QMainWindow,QDialog {background:#0a111b;}
QPushButton,QComboBox,QLineEdit,QSpinBox,QDoubleSpinBox { background:#142233; border:1px solid #304358;
 border-radius:7px; padding:7px 12px; min-height:19px; }
QPushButton {font-weight:600;}
QPushButton:hover,QComboBox:hover {background:#20364a;border-color:#537088;}
QPushButton:checked {color:#65e3ca; background:#153b3c; border-color:#275954;}
QPushButton:disabled,QComboBox:disabled,QSpinBox:disabled,QDoubleSpinBox:disabled,QCheckBox:disabled {color:#738297;}
QPushButton#main {background:#55e2c1;color:#09201f;border-color:#55e2c1;}
QPushButton#main:hover {background:#89efd5;}
QPushButton#main:disabled {background:#26433e;color:#899b96;border-color:#26433e;}
QComboBox::drop-down {width:22px; border:none;}
QComboBox QAbstractItemView {background:#172537;color:#eef5fa;selection-background-color:#225148;outline:none;}
QToolTip {color:#f1f7ff;background:#23384a; padding:6px;border:1px solid #63768b;}
QSlider::groove:horizontal {height:5px; background:#2a3d52; border-radius:2px;}
QSlider::sub-page:horizontal {background:#55e2c1; border-radius:2px;}
QSlider::handle:horizontal {background:#ecfffb;width:13px;margin:-5px 0;border-radius:6px;}
QCheckBox {spacing:8px;}
QTableWidget {border:1px solid #24374a; border-radius:8px;background:#101c2b;alternate-background-color:#142131;
selection-background-color:#1a494b; selection-color:#FFFFFF; outline:none;}
QHeaderView::section {background:#1b2c40; color:#bfd2e9; border:0;padding:9px 5px;font-weight:600; font-size:12px;}
QScrollBar:vertical {width:10px;background:#112030;} QScrollBar::handle:vertical {background:#375067;min-height:20px;border-radius:4px;}
QProgressBar {border:0; border-radius:5px; background:#24384e;height:10px;} QProgressBar::chunk {background:#55e2c1;border-radius:5px;}
"""
ICONS = {
    "road": '<path d="M8 3 3 21M16 3l5 18M12 3v3m0 4v3m0 4v4"/>',
    "open": '<path d="M3 6h7l2 3h9v11H3zM12 12v6m-3-3h6"/>',
    "play": '<path d="M6 4 20 12 6 20Z" fill="currentColor"/>',
    "pause": '<path d="M8 5v14m8-14v14" stroke-width="4"/>',
    "restart": '<path d="M4 5v6h6M4 11a8 8 0 1 1 2 7"/>',
    "loop": '<path d="m16 2 4 4-4 4M4 12V9q0-3 3-3h13M8 22l-4-4 4-4m12-2v3q0 3-3 3H4"/>',
    "full": '<path d="M4 9V4h5M15 4h5v5M4 15v5h5m6 0h5v-5"/>',
    "file": '<path d="M5 3h9l5 5v13H5zM14 3v6h5M9 13h6m-6 4h6"/>',
    "live": '<rect x="3" y="4" width="18" height="13" rx="2"/><path d="M8 21h8m-4-4v4"/>',
    "history": '<path d="M3 5v6h6M3 11a9 9 0 1 1 2 7m7-11v6l3 2"/>',
    "chart": '<path d="M4 20V9m8 11V4m8 16v-7"/>',
    "folder": '<path d="M2 19V5h7l3 3h9v11H2zm0 0 3-8h17l-2 8"/>',
}


def icon(name, color=TEXT, n=20):
    body = ICONS[name].replace("currentColor", color)
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.9">{body}</svg>'
    pix = QPixmap(n * 2, n * 2)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    QSvgRenderer(svg.encode()).render(p)
    p.end()
    pix.setDevicePixelRatio(2)
    return QIcon(pix)


def button(text, fn, ico="", main=False, tip=""):
    b = QPushButton(text)
    if main:
        b.setObjectName("main")
    if ico:
        b.setIcon(icon(ico, "#082823" if main else TEXT))
    if tip:
        b.setToolTip(tip)
    b.setCursor(Qt.PointingHandCursor)
    b.clicked.connect(fn)
    b.setAutoDefault(False)
    return b


def label(text, size=14, color=DIM, bold=False):
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    w.setStyleSheet(f"color:{color}; font-size:{size}px;font-weight:{700 if bold else 400};")
    return w


def layout(typ=QVBoxLayout, space=10):
    lay = typ()
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(space)
    return lay


def rect(p, x, y, w, h, fill=CARD, r=12, edge=None):
    p.setPen(QPen(QColor(edge), 1) if edge else Qt.NoPen)
    p.setBrush(QColor(fill))
    p.drawRoundedRect(QRectF(x, y, w, h), r, r)


def text(p, x, y, w, h, s, size=14, color=TEXT, bold=False, align=LEFT):
    f = QFont("Segoe UI" if os.name == "nt" else "DejaVu Sans")
    f.setPixelSize(round(size))
    if bold:
        f.setWeight(QFont.DemiBold)
    p.setFont(f)
    p.setPen(QColor(color))
    while p.fontMetrics().horizontalAdvance(str(s)) > w and f.pixelSize() > 11:
        f.setPixelSize(f.pixelSize() - 1)
        p.setFont(f)
    p.drawText(
        QRectF(x, y, w, h),
        align,
        p.fontMetrics().elidedText(str(s), Qt.ElideRight, int(w)),
    )


def fit(src, area):
    k = min(area.width() / max(1, src.width()), area.height() / max(1, src.height()))
    w, h = src.width() * k, src.height() * k
    return QRectF(area.center().x() - w / 2, area.center().y() - h / 2, w, h)


def picture(p, pic, area, msg="No plate captured", dark=True):
    rect(p, area.x(), area.y(), area.width(), area.height(), BG if dark else "#F0F4F8", 8)
    if pic is not None and not pic.isNull():
        p.drawImage(fit(pic, area.adjusted(5, 5, -5, -5)), pic)
    else:
        text(
            p,
            area.x() + 4,
            area.y(),
            area.width() - 8,
            area.height(),
            msg,
            13,
            DIM if dark else "#526277",
            False,
            MID,
        )


def image(frame):
    buf = np.ascontiguousarray(frame)
    h, w = buf.shape[:2]
    return QImage(buf.data, w, h, buf.strides[0], QImage.Format_BGR888).copy()


def stamp(t):
    n = round(t * 100)
    return f"{n // 6000:02d}:{n // 100 % 60:02d}.{n % 100:02d}"


def region(row):
    if row.get("plate_status") == "Review link":
        return "Review link"
    c = row.get("country", "Unknown")
    if not c or c == "Unknown":
        return "Unknown"
    score = row.get("top_region_score")
    if not score:
        return c
    return c + "  " + (">99%" if float(score) > 0.99 else f"{float(score):.0%}")


def ident(r):
    return f"#{int(r['vehicle_id']):04d}"


class Session:
    def __init__(self, path):
        self.path = path
        self.summary = eng.read(path / "summary.json")
        self.name = self.summary.get("source", path.name + ".mp4")
        self.gates = (
            eng.read(path / "current_gates.json")
            if (path / "current_gates.json").exists()
            else {}
        )
        self.mode = self.summary.get("mode", "timing_only")
        self.metres = self.gates.get("metres")
        self.limit = (
            self.gates.get("limit")
            if self.mode == "measured_distance" and self.gates.get("validated") and self.metres
            else None
        )
        self.demo = self.mode == "demo_assumed"
        self.seconds = self.mode == "timing_only"
        self.kind = (
            "Demo speed" if self.demo else "Gate time" if self.seconds else "Est. speed"
        )
        self.notice = (
            "DEMO    /    Assumed 10 m • speeds are illustrative"
            if self.demo
            else "TIMING ONLY    /    No measured distance"
            if self.seconds
            else f"MEASURED    /    {self.metres} m • estimated speeds"
        )
        if self.limit:
            self.notice += f"    /    Limit {self.limit:g} km/h"
        with (path / "vehicle_counts.csv").open(encoding="utf-8-sig", newline="") as f:
            self.rows = sorted(
                csv.DictReader(f),
                key=lambda row: (
                    int(row["frame_number"]),
                    float(row["timestamp_seconds"]),
                ),
            )
        self.indices = [int(r["frame_number"]) for r in self.rows]
        self.duration = self.summary["frames"] / self.summary["fps"]
        self.fps = self.summary["fps"]
        self.n = self.summary["frames"]
        self.cache = {}
        self.bounds = None
        if (path / "tracks.json").exists():
            self.bounds = eng.clip_bounds(eng.read(path / "tracks.json")["size"])
        elif self.name == "traffic5.mp4":
            self.bounds = (0, 0, 405, 720)

    def pic(self, r, kind="plates"):
        if kind != "vehicles" and not r.get("plate"):
            return None
        key = (kind, r["vehicle_id"])
        if key not in self.cache:
            file = (
                f"vehicle_{int(r['vehicle_id']):04d}.jpg"
                if kind == "vehicles"
                else Path(r["plate"]).name
            )
            if len(self.cache) > 120:
                self.cache.clear()
            self.cache[key] = QImage(str(self.path / kind / file))
        return self.cache[key]

    def value(self, r, frame=None):
        if frame is not None and int(r.get("speed_frame") or 0) > frame:
            return "—"
        if self.seconds:
            return f"{float(r['travel_seconds']):.2f} s" if r.get("travel_seconds") else "—"
        if r.get("speed_note"):
            return "Review gates"
        if r.get("speed_kmh"):
            return f"{float(r['speed_kmh']):.1f} km/h"
        return "—"

    def flag(self, r):
        return bool(self.limit and r.get("speed_kmh") and float(r["speed_kmh"]) > self.limit)

    def breakdown(self):
        return Counter(r["vehicle_class"] for r in self.rows)

    def histogram(self):
        step = max(1, math.ceil(self.duration / 10))
        bars = [0] * max(1, math.ceil(self.duration / step))
        for r in self.rows:
            bars[min(len(bars) - 1, int(float(r["timestamp_seconds"]) / step))] += 1
        return step, bars


class Menu(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(DIM), 1.7))
        x, y = self.width() - 16, self.height() / 2
        p.drawLine(QPointF(x - 4, y - 2), QPointF(x, y + 2))
        p.drawLine(QPointF(x, y + 2), QPointF(x + 4, y - 2))
        p.end()


class View(QWidget):
    hit = Signal()

    def __init__(self):
        super().__init__()
        self.img = None
        self.setMinimumSize(110, 100)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        rect(p, 0, 0, self.width(), self.height(), "#060c12", 10)
        if self.img is not None:
            p.drawImage(fit(self.img, QRectF(self.rect())), self.img)
        else:
            text(
                p,
                10,
                0,
                self.width() - 20,
                self.height(),
                "Open a recording to start",
                16,
                DIM,
                False,
                MID,
            )
        p.end()

    def mouseReleaseEvent(self, e):
        self.hit.emit()


class Seek(QSlider):
    jump = Signal(int)

    def mousePressEvent(self, e):
        self.drag = True
        self.mouseMoveEvent(e)

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton:
            self.setValue(
                round(
                    self.maximum()
                    * max(0, min(1, (e.position().x() - 6) / (self.width() - 12)))
                )
            )

    def mouseReleaseEvent(self, e):
        self.drag = False
        self.jump.emit(self.value())


class Monitor(QWidget):
    selected = Signal(int)

    def __init__(self):
        super().__init__()
        self.s = None
        self.frame = 1
        self.setMinimumHeight(395)
        self.hits = []
        self.setMouseTracking(True)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        self.hits = []
        w, h = self.width(), self.height()
        s = self.s
        n = bisect.bisect_right(s.indices, self.frame) if s else 0
        rows = s.rows[:n] if s else []
        down = sum(r["direction"] == "DOWN" for r in rows)
        compact = h < 505
        top = 66 if compact else 86
        for i, (title, num, co) in enumerate(
            [("Total crossings", n, TEXT), ("Down", down, TEAL), ("Up", n - down, BLUE)]
        ):
            width = (w - 20) / 3
            x = i * (width + 10)
            rect(p, x, 0, width, top, CARD, 11, EDGE)
            text(p, x + 16, 9, width - 30, 19, title, 13, DIM, True)
            text(
                p,
                x + 15,
                26,
                width - 30,
                top - 30,
                num,
                26 if compact else 34,
                co,
                True,
            )
        y = top + 12
        bh = max(161, min(265, int(h * 0.4)))
        rect(p, 0, y, w, bh, CARD, 12, EDGE)
        text(p, 17, y + 10, w - 32, 22, "LATEST CROSSING", 12, TEAL, True)
        if rows:
            r = rows[-1]
            text(
                p,
                17,
                y + 33,
                w - 168,
                27,
                f"{r['vehicle_class']}  {ident(r)}    ·    {r['direction'].title()}",
                20,
                TEXT,
                True,
            )
            text(
                p,
                w - 148,
                y + 32,
                130,
                25,
                stamp(float(r["timestamp_seconds"])),
                15,
                DIM,
                False,
                RIGHT,
            )
            a = QRectF(16, y + 68, w * 0.235, bh - 84)
            b = QRectF(a.right() + 10, y + 68, w * 0.39, bh - 111)
            picture(p, s.pic(r, "vehicles"), a, "No photo")
            picture(p, s.pic(r), b)
            text(
                p,
                b.x(),
                b.bottom() + 2,
                b.width(),
                26,
                "OCR   " + plate_ocr.caption(r),
                15,
                TEAL if r.get("ocr_text") else DIM,
                True,
                MID,
            )
            self.hits.append((QRectF(0, y, w, bh), n - 1))
            x = b.right() + 16
            room = w - x - 10
            g = (bh - 82) / 4
            yy = y + 66
            text(
                p,
                x,
                yy,
                room,
                g,
                "Plate source"
                if r.get("plate_status") == "Review link"
                else "Region / model score",
                13,
                DIM,
            )
            text(p, x, yy + g - 3, room, g, region(r), 18, TEXT, True)
            show_flag = s.flag(r) and s.value(r, self.frame) != "—"
            text(
                p,
                x,
                yy + g * 2,
                room,
                g,
                "Above limit" if show_flag else s.kind,
                13,
                RED if show_flag else DIM,
            )
            text(
                p,
                x,
                yy + g * 3 - 3,
                room,
                g,
                s.value(r, self.frame),
                21,
                RED if show_flag else GOLD,
                True,
            )
        else:
            text(
                p,
                10,
                y + 25,
                w - 20,
                bh - 40,
                "Waiting for a vehicle to cross the yellow line"
                if s
                else "Select Open video to begin",
                17,
                DIM,
                False,
                MID,
            )
        y += bh + 13
        text(p, 2, y, w - 4, 22, "PREVIOUS CROSSINGS", 12, DIM, True)
        text(p, 2, y, w - 4, 22, "Select a row to review", 12, DIM, False, RIGHT)
        y += 28
        count = max(1, min(6, int((h - y) / 46)))
        row_h = min(63, (h - y) / count)
        for j, k in enumerate(range(n - 2, max(-1, n - 2 - count), -1)):
            r = rows[k]
            yy = y + j * row_h
            box = QRectF(0, yy, w, row_h - 4)
            self.hits.append((box, k))
            rect(p, 0, yy, w, row_h - 4, CARD, 7)
            picture(p, s.pic(r), QRectF(7, yy + 4, w * 0.16, row_h - 12), "No plate")
            for xx, ww, val, col in [
                (0.19, 0.11, ident(r), TEXT),
                (0.305, 0.14, r["vehicle_class"], DIM),
                (0.45, 0.10, r["direction"].title(), TEAL),
                (0.565, 0.2, region(r), TEXT),
                (0.79, 0.19, s.value(r, self.frame), RED if s.flag(r) else GOLD),
            ]:
                text(
                    p,
                    w * xx,
                    yy,
                    w * ww,
                    row_h - 4,
                    val,
                    14,
                    col,
                    xx == 0.19,
                    RIGHT if xx == 0.79 else LEFT,
                )
        p.end()

    def mouseMoveEvent(self, e):
        self.setCursor(
            Qt.PointingHandCursor
            if any(a.contains(e.position()) for a, k in self.hits)
            else Qt.ArrowCursor
        )

    def mouseReleaseEvent(self, e):
        for a, k in self.hits:
            if a.contains(e.position()):
                self.selected.emit(k)
                break


class History(QWidget):
    selected = Signal(int)

    def __init__(self):
        super().__init__()
        self.s = None
        lay = layout()
        self.setLayout(lay)
        row = layout(QHBoxLayout)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText("Search ID, plate number, vehicle type, region…")
        self.search.textChanged.connect(self.refresh)
        self.direction = Menu()
        self.direction.addItems(["All directions", "Down", "Up"])
        self.kind = Menu()
        self.kind.addItems(["All records", "With plate", "No plate", "Above limit"])
        for c in (self.direction, self.kind):
            c.currentIndexChanged.connect(self.refresh)
        row.addWidget(self.search, 1)
        row.addWidget(self.direction)
        row.addWidget(self.kind)
        lay.addLayout(row)
        self.table = QTableWidget(0, 7)
        t = self.table
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.setAlternatingRowColors(True)
        t.verticalHeader().hide()
        t.verticalHeader().setDefaultSectionSize(57)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        t.setShowGrid(False)
        t.setIconSize(QSize(100, 42))
        t.cellClicked.connect(self.open)
        QShortcut(
            QKeySequence("Return"),
            t,
            activated=lambda: self.open(t.currentRow(), 0),
            context=Qt.WidgetShortcut,
        )
        lay.addWidget(t, 1)
        self.note = label("")
        lay.addWidget(self.note)

    def open(self, row, col):
        if row >= 0:
            self.selected.emit(self.table.item(row, 0).data(Qt.UserRole))

    def refresh(self, *args):
        s = self.s
        if s is None:
            return
        q = self.search.text().strip().lower()
        a = self.direction.currentText().upper()
        b = self.kind.currentIndex()
        t = self.table
        t.setHorizontalHeaderLabels(
            ["Time", "Vehicle", "Direction", "Plate", "Region", s.kind, "Plate OCR"]
        )
        t.setRowCount(0)
        for k, r in enumerate(s.rows):
            values = [
                stamp(float(r["timestamp_seconds"])),
                ident(r) + "\n" + r["vehicle_class"],
                r["direction"].title(),
                "",
                region(r),
                s.value(r),
                (r.get("ocr_text") or r.get("ocr_status") or "Not run")
                + "\n"
                + plate_ocr.evidence(r).replace(" frames", ""),
            ]
            if (
                q not in " ".join(values).lower()
                and "".join(q.split()) not in r.get("ocr_text", "").lower()
                or (self.direction.currentIndex() and a != r["direction"])
            ):
                continue
            if (
                (b == 1 and not r["plate"])
                or (b == 2 and r["plate"])
                or (b == 3 and not s.flag(r))
            ):
                continue
            i = t.rowCount()
            t.insertRow(i)
            for j, val in enumerate(values):
                it = QTableWidgetItem(val)
                it.setTextAlignment(Qt.AlignCenter)
                it.setData(Qt.UserRole, k)
                if j == 3:
                    pic = s.pic(r)
                    if pic and not pic.isNull():
                        it.setIcon(QIcon(QPixmap.fromImage(pic)))
                    else:
                        it.setText("—")
                if j == 5 and s.flag(r):
                    it.setForeground(QColor(RED))
                t.setItem(i, j, it)
        self.note.setText(
            f"{t.rowCount()} of {len(s.rows)} crossings   •   Select a row to inspect it"
            if b != 3 or s.limit
            else "Alerts require a validated calibration and speed limit."
        )

    def load(self, s):
        self.s = None
        self.search.clear()
        self.kind.setCurrentIndex(0)
        self.direction.setCurrentIndex(0)
        self.s = s
        self.refresh()


def perf_summary(summary):
    perf = summary["performance"]
    elapsed = perf.get("elapsed_s", 0)
    rate = perf.get("tracking_fps")
    brief = f"{perf.get('device', '')}   •   {elapsed:.1f} s total"
    if rate:
        brief += f"   •   {rate:.1f} tracking FPS"
    return brief


def clock(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes:02d}:{seconds:02d}"


class Stats(QWidget):
    def __init__(self):
        super().__init__()
        self.s = None

    def paintEvent(self, e):
        s = self.s
        if not s:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        n = len(s.rows)
        linked = s.summary.get("review_links", 0)
        cards = [
            ("All crossings", str(n)),
            (
                "Plate images",
                (
                    f"{s.summary.get('direct_plates', 0)} + {linked} to check"
                    if linked
                    else str(sum(bool(r["plate"]) for r in s.rows))
                ),
            ),
            ("OCR reads", str(s.summary.get("ocr_reads", "—"))),
            ("Timed", str(sum(bool(r["travel_seconds"]) for r in s.rows))),
            ("Above limit", str(sum(s.flag(r) for r in s.rows)) if s.limit else "Off"),
        ]
        width = (w - 40) / 5
        for i, (key, val) in enumerate(cards):
            x = i * (width + 10)
            rect(p, x, 0, width, 74, CARD)
            text(p, x + 12, 9, width - 24, 20, key, 13, DIM)
            text(p, x + 12, 32, width - 24, 33, val, 23, TEAL if i in (1, 2) else TEXT, True)
        bh = (h - 135) * 0.48
        rect(p, 0, 87, w, bh)
        text(p, 16, 97, w - 32, 22, "Vehicle types", 17, TEXT, True)
        types = s.breakdown().most_common()
        gap = min(47, (bh - 44) / max(1, len(types)))
        for i, (key, num) in enumerate(types):
            y = 126 + i * gap
            text(p, 18, y, 120, gap, key, 14, DIM)
            rect(p, 146, y + gap / 2 - 5, w - 230, 10, EDGE, 5)
            rect(
                p,
                146,
                y + gap / 2 - 5,
                (w - 230) * num / max(n, 1),
                10,
                COLORS[i % 6],
                5,
            )
            text(p, w - 76, y, 58, gap, num, 16, TEXT, True, RIGHT)
        y = 100 + bh
        rect(p, 0, y, w, h - y - 34)
        step, bars = s.histogram()
        text(
            p,
            16,
            y + 9,
            w - 32,
            26,
            f"Crossings per {step} second" + ("s" if step != 1 else ""),
            16,
            TEXT,
            True,
        )
        dx = (w - 30) / len(bars)
        for i, v in enumerate(bars):
            x = 15 + i * dx
            bar = (h - y - 120) * v / max(1, max(bars))
            rect(
                p,
                x + dx * 0.16,
                h - 70 - bar,
                dx * 0.68,
                max(2, bar),
                BLUE if v else EDGE,
                4,
            )
            text(p, x, h - 92 - bar, dx, 20, v, 12, TEXT, True, MID)
            text(p, x, h - 69, dx, 25, f"{i * step}s", 12, DIM, False, MID)
        text(
            p,
            0,
            h - 29,
            w,
            29,
            (
                "Full recording   •   "
                if not s.summary.get("performance")
                else perf_summary(s.summary) + "   •   "
            )
            + (
                "Speed alerts require validated measurements"
                if not s.limit
                else f"Speed limit {s.limit:g} km/h"
            ),
            13,
            DIM,
        )
        p.end()


class Gates(View):
    def __init__(self):
        super().__init__()
        self.lines = [
            np.array(eng.COUNT_LINE),
            np.array(eng.START_LINE),
            np.array(eng.COUNT_LINE),
        ]
        self.linked = True
        self.drag = None
        self.setCursor(Qt.CrossCursor)

    def display(self):
        return fit(self.img, QRectF(self.rect()))

    def point(self, i, j):
        area = self.display()
        x, y = self.lines[i][j]
        return QPointF(area.left() + area.width() * x, area.top() + area.height() * y)

    def paintEvent(self, e):
        super().paintEvent(e)
        if self.img is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        for i, col in enumerate((GOLD, CYAN, "#ff9077")):
            if i == 2 and self.linked:
                continue
            a, b = self.point(i, 0), self.point(i, 1)
            p.setPen(QPen(QColor(col), 3))
            p.drawLine(a, b)
            p.setBrush(QColor(col))
            p.setPen(QPen(QColor(BG), 2))
            for pt in (a, b):
                p.drawEllipse(pt, 7, 7)
            title = ["Count + B" if self.linked else "Count", "A", "B"][i]
            x = (a.x() + b.x()) / 2
            y = (a.y() + b.y()) / 2
            rect(p, x - 42, y - 22, 84, 20, BG, 5)
            text(p, x - 42, y - 22, 84, 20, title, 12, col, True, MID)
        p.end()

    def mousePressEvent(self, e):
        if self.img is None:
            return
        dist, i, j = min(
            ((self.point(i, j) - e.position()).manhattanLength(), i, j)
            for i in range(2 if self.linked else 3)
            for j in range(2)
        )
        if dist < 26:
            self.drag = (i, j)

    def mouseMoveEvent(self, e):
        if self.drag is None:
            return
        a = self.display()
        p = e.position() - a.topLeft()
        i, j = self.drag
        self.lines[i][j] = np.clip([p.x() / a.width(), p.y() / a.height()], 0, 1)
        self.update()

    def mouseReleaseEvent(self, e):
        self.drag = None


class Setup(QDialog):
    def __init__(self, parent, file):
        super().__init__(parent)
        self.setWindowTitle("New analysis")
        self.file = file
        self.resize(min(parent.width() - 30, 1040), min(704, parent.height() - 20))
        self.spec = None
        box = QHBoxLayout(self)
        box.setSpacing(18)
        left = layout()
        self.g = Gates()
        left.addWidget(self.g, 1)
        seek = QSlider(Qt.Horizontal)
        left.addWidget(seek)
        box.addLayout(left, 1)
        right = layout(QVBoxLayout, 9)
        side = QWidget()
        side.setLayout(right)
        side.setFixedWidth(385)
        box.addWidget(side)
        right.addWidget(label("Set up analysis", 22, TEXT, True))
        right.addWidget(label(file.name[:48], 14, TEAL))
        note = label(
            "Drag both ends of each line across the same lane. Yellow counts vehicles. Cyan starts timing for approaching traffic. Draw each line left to right.",
            13,
        )
        note.setWordWrap(True)
        right.addWidget(note)
        self.link = QCheckBox("Use the yellow line as timing gate B")
        self.link.setChecked(True)
        self.link.toggled.connect(self.linked)
        right.addWidget(self.link)
        right.addWidget(button("Reset lines", self.reset))
        self.mode = Menu()
        self.mode.addItems(
            [
                "Timing only • seconds",
                "Demo • assume 10 metres",
                "Measured distance • km/h",
            ]
        )
        self.distance = QDoubleSpinBox()
        self.distance.setRange(0, 10000)
        self.distance.setSuffix(" m")
        self.distance.setSpecialValueText("Enter distance")
        right.addWidget(self.mode)
        right.addWidget(self.distance)
        self.valid = QCheckBox("I verified the speeds against a reference")
        right.addWidget(self.valid)
        self.limit = QSpinBox()
        self.limit.setRange(0, 400)
        self.limit.setSuffix(" km/h")
        self.limit.setSpecialValueText("Alerts off • set a speed limit")
        right.addWidget(self.limit)
        self.valid.toggled.connect(self.changed)
        self.mode.currentIndexChanged.connect(self.changed)
        self.reuse = QCheckBox("Reuse tracks for identical footage")
        self.reuse.setChecked(True)
        self.reuse.setToolTip(
            "Use compatible V6.1 or V6.2 scans of this video with the same yellow line."
        )
        self.regions = QCheckBox("Suggest plate regions")
        self.regions.setChecked(True)
        self.dense = QCheckBox("Scan plates every frame (adaptive when off)")
        self.reuse.toggled.connect(self.changed)
        for obj in (self.reuse, self.regions, self.dense):
            right.addWidget(obj)
        self.changed()
        right.addStretch()
        foot = layout(QHBoxLayout)
        foot.addWidget(button("Cancel", self.reject))
        foot.addWidget(button("Analyze video", self.submit, "play", True), 1)
        right.addLayout(foot)
        self.cap = eng.open_video(file)
        seek.setRange(0, max(0, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1))
        seek.setTracking(False)
        seek.valueChanged.connect(self.preview)
        self.finished.connect(lambda *_: self.cap.release())
        self.preview(0)
        if self.g.img is None:
            self.cap.release()
            raise ValueError("Could not read the video. Please try a different file.")

    def preview(self, i):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = self.cap.read()
        if ok:
            k = min(1, 1280 / max(frame.shape[:2]))
            self.g.img = image(
                cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            )
            self.g.update()

    def changed(self, *_):
        active = self.mode.currentIndex() == 2
        self.distance.setEnabled(active)
        self.valid.setEnabled(active)
        self.limit.setEnabled(active and self.valid.isChecked())
        self.dense.setEnabled(True)

    def linked(self, b):
        self.g.linked = b
        if not b:
            self.g.lines[2] = self.g.lines[0].copy()
            self.g.lines[2][:, 1] = np.clip(self.g.lines[2][:, 1] + 0.11, 0, 1)
        self.g.update()

    def reset(self):
        self.g.lines = [
            np.array(eng.COUNT_LINE),
            np.array(eng.START_LINE),
            np.array(eng.COUNT_LINE),
        ]
        self.link.setChecked(True)
        self.g.update()

    def submit(self):
        count, a, b = [q.tolist() for q in self.g.lines]
        if self.g.linked:
            b = count
        m = self.mode.currentIndex()
        metres = self.distance.value() if m == 2 else None
        try:
            if count[1][0] - count[0][0] < 0.05:
                raise ValueError("Draw the yellow line from left to right.")
            eng.make_lines(dict(gates=[a, b], metres=metres), [1, 1])
        except ValueError as err:
            QMessageBox.warning(self, "Check your gates", str(err))
            return
        self.spec = dict(
            source=str(self.file),
            count=count,
            start=a,
            end=b,
            mode=["timing_only", "demo_assumed", "measured_distance"][m],
            distance=metres,
            validated=m == 2 and self.valid.isChecked(),
            limit=self.limit.value(),
            reuse=self.reuse.isChecked(),
            regions=self.regions.isChecked(),
            stride=1 if self.dense.isEnabled() and self.dense.isChecked() else 2,
        )
        self.accept()


def report(s, destination):
    from PySide6.QtCore import QMarginsF

    pdf = QPdfWriter(str(destination))
    pdf.setResolution(144)
    pdf.setPageSize(QPageSize(QPageSize.A4))
    pdf.setPageMargins(QMarginsF(0, 0, 0, 0), QPageLayout.Millimeter)
    pdf.setTitle("Smart Traffic | " + s.name)
    p = QPainter(pdf)
    if not p.isActive():
        raise OSError("Cannot open the PDF for writing.")
    ink = "#10263B"
    muted = "#50677F"
    accent = "#087664"
    chunks = [s.rows[:7]] + [s.rows[i : i + 11] for i in range(7, len(s.rows), 11)]
    try:
        for page, items in enumerate(chunks):
            if page and not pdf.newPage():
                raise OSError("Cannot add report page")
            p.resetTransform()
            p.scale(pdf.width() / 840, pdf.height() / 1188)
            p.setRenderHint(QPainter.Antialiasing)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            rect(p, 0, 0, 840, 1188, "#FFFFFF", 0)
            text(
                p,
                42,
                30,
                480,
                24,
                "SMART TRAFFIC    /    CROSSING REPORT",
                14,
                accent,
                True,
            )
            text(
                p,
                530,
                30,
                268,
                24,
                f"{s.n:,} frames    •    {s.fps:.2f} fps",
                13,
                muted,
                False,
                RIGHT,
            )
            text(p, 42, 62, 740, 42, s.name, 27, ink, True)
            rect(p, 42, 115, 756, 42, "#FFF3DB" if s.demo else "#E2F7F1", 6)
            text(p, 56, 115, 725, 42, s.notice, 15, "#814D08" if s.demo else accent, True)
            y = 179
            if page == 0:
                n = len(s.rows)
                down = sum(r["direction"] == "DOWN" for r in s.rows)
                for i, (name, val) in enumerate(
                    [
                        ("Crossings", n),
                        ("Down / up", f"{down} / {n - down}"),
                        (
                            "Direct plates",
                            sum(
                                bool(r["plate"]) and r.get("plate_status") != "Review link"
                                for r in s.rows
                            ),
                        ),
                        ("OCR reads", s.summary.get("ocr_reads", "Not run")),
                        ("Timed", sum(bool(r.get("travel_seconds")) for r in s.rows)),
                    ]
                ):
                    x = 42 + i * 153
                    rect(p, x, y, 144, 76, "#F0F5FA", 8)
                    text(p, x + 13, y + 9, 120, 20, name, 14, muted)
                    text(p, x + 13, y + 30, 120, 36, val, 24, ink, True)
                y += 98
                text(p, 42, y, 320, 24, "Vehicle types", 17, ink, True)
                step, bars = s.histogram()
                text(p, 424, y, 360, 24, f"Crossings per {step} s", 17, ink, True)
                for j, (name, num) in enumerate(s.breakdown().most_common(4)):
                    yy = y + 35 + j * 32
                    text(p, 42, yy, 112, 23, name, 14, muted)
                    rect(p, 164, yy + 6, 182, 10, "#E4EBF0", 4)
                    rect(p, 164, yy + 6, 182 * num / max(1, n), 10, accent, 4)
                    text(p, 350, yy, 42, 23, num, 14, ink, True, RIGHT)
                for j, v in enumerate(bars):
                    dx = 367 / len(bars)
                    x = 424 + j * dx
                    bh = v * 83 / max(1, max(bars))
                    rect(p, x + 4, y + 137 - bh, dx - 9, max(1, bh), "#377EBD", 3)
                    text(p, x, y + 114 - bh, dx, 22, v, 12, ink, True, MID)
                    text(
                        p,
                        x,
                        y + 139,
                        dx,
                        22,
                        str(j * step) + "s",
                        11,
                        muted,
                        False,
                        MID,
                    )
                y += 183
            rect(p, 42, y, 756, 37, ink, 5)
            cols = [(52, 88), (146, 101), (251, 141), (406, 144), (558, 118), (681, 110)]
            for (x, w), v in zip(
                cols, ["Time", "Vehicle", "Plate image", "Plate OCR", "Region score", s.kind]
            ):
                text(p, x, y, w, 37, v, 13, "#FFFFFF", True)
            y += 42
            if not items:
                text(p, 48, y + 15, 700, 44, "No crossings were recorded.", 16, muted)
            for j, r in enumerate(items):
                if j % 2 == 0:
                    rect(p, 42, y, 756, 70, "#F2F6F9", 4)
                text(
                    p, 52, y + 10, 88, 25, stamp(float(r["timestamp_seconds"])), 14, ink, True
                )
                text(p, 52, y + 35, 88, 23, r["direction"].title(), 13, muted)
                text(p, 146, y + 10, 101, 25, ident(r), 15, ink, True)
                text(p, 146, y + 35, 101, 23, r["vehicle_class"], 13, muted)
                picture(p, s.pic(r), QRectF(251, y + 6, 141, 58), "No plate", False)
                value = r.get("ocr_text")
                status = r.get("ocr_status") or "Not run"
                text(
                    p,
                    406,
                    y + 10,
                    144,
                    25,
                    value or status,
                    15,
                    accent if value else muted,
                    True,
                )
                text(p, 406, y + 35, 144, 23, plate_ocr.evidence(r), 13, muted)
                text(p, 558, y, 118, 70, region(r), 14, ink)
                text(
                    p,
                    681,
                    y,
                    110,
                    70,
                    s.value(r) + (" *" if s.flag(r) else ""),
                    14,
                    "#B02A24" if s.flag(r) else ink,
                    True,
                )
                y += 75
            if page == len(chunks) - 1 and y < 824 and "ocr_reads" in s.summary:
                y += 24
                rect(p, 42, y, 756, 158, "#EFF7F5", 8)
                text(p, 58, y + 10, 728, 28, "How to review the readings", 17, accent, True)
                text(
                    p,
                    58,
                    y + 43,
                    721,
                    23,
                    "Each source frame has one vote. The original and corrected crops must give the same number.",
                    14,
                    ink,
                )
                text(
                    p,
                    58,
                    y + 68,
                    721,
                    23,
                    "Each character must score at least 85%, and the mean character score must reach 95%.",
                    14,
                    ink,
                )
                text(
                    p,
                    58,
                    y + 93,
                    721,
                    23,
                    "The fraction counts matching frames out of all eligible frames. Uncertain readings stay blank.",
                    14,
                    ink,
                )
                text(
                    p,
                    58,
                    y + 118,
                    721,
                    23,
                    "A region can still be suggested when the number is unclear. Check the vehicle and plate together.",
                    14,
                    ink,
                )
            text(
                p,
                42,
                1037,
                756,
                24,
                "OCR requires at least 3 matching frames and 75% agreement. Review link means the vehicle match is uncertain.",
                13,
                muted,
            )
            text(
                p,
                42,
                1062,
                756,
                24,
                "OCR and region scores are model estimates. Compare each reading with the image before use.",
                13,
                muted,
            )
            note = (
                "* Above the selected limit. Check the vehicle and timing before acting."
                if s.limit
                else "Speed alerts were disabled. A dash indicates unavailable timing or speed."
            )
            text(p, 42, 1086, 756, 24, note, 13, muted)
            text(
                p,
                42,
                1132,
                580,
                22,
                "Smart Traffic   /   Recorded video review",
                13,
                accent,
                True,
            )
            text(
                p,
                615,
                1132,
                183,
                22,
                f"{page + 1}  /  {len(chunks)}",
                14,
                ink,
                True,
                RIGHT,
            )
    finally:
        p.end()


class Dashboard(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Smart Traffic 6.2   /   Vehicle monitoring")
        self.setWindowIcon(icon("road", TEAL, 36))
        self.setMinimumSize(980, 620)
        self.resize(1366, 800)
        self.s = self.cap = self.proc = None
        self.index = 0
        self.playing = False
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        main = QWidget()
        self.setCentralWidget(main)
        root = QVBoxLayout(main)
        root.setSpacing(12)
        root.setContentsMargins(20, 14, 20, 14)
        head = layout(QHBoxLayout, 10)
        logo = QLabel()
        logo.setPixmap(icon("road", TEAL, 32).pixmap(32, 32))
        head.addWidget(logo)
        head.addWidget(label("Smart Traffic", 23, TEXT, True))
        head.addWidget(label("V6.2", 12, TEAL, True))
        head.addStretch()
        self.files = Menu()
        self.files.setMinimumWidth(180)
        self.files.setMaximumWidth(350)
        self.files.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.files.currentIndexChanged.connect(self.switch)
        head.addWidget(self.files, 2)
        self.folder = button(
            "", self.show_folder, "folder", tip="Open results, CSVs and plate images"
        )
        self.pdf = button("PDF report", self.pdf_save, "file")
        self.open_btn = button("Open video", self.choose, "open", True)
        for b in [self.folder, self.pdf, self.open_btn]:
            head.addWidget(b)
        root.addLayout(head)
        self.jobbar = QWidget()
        bj = layout(QHBoxLayout)
        self.jobbar.setLayout(bj)
        self.jobnote = label("Analyzing", 13, TEAL, True)
        self.job_clock = QTimer(self)
        self.job_clock.timeout.connect(self.show_progress)
        self.job_clock.setInterval(500)
        self.jobnote.setToolTip(
            "FPS and ETA refer to the current stage. GPU load covers the entire graphics card."
        )
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        bj.addWidget(self.jobnote)
        bj.addWidget(self.progress, 1)
        bj.addWidget(button("Cancel analysis", self.abort))
        self.jobbar.hide()
        root.addWidget(self.jobbar)
        body = layout(QHBoxLayout, 20)
        self.body = body
        root.addLayout(body, 1)
        self.left = layout(QVBoxLayout, 8)
        body.addLayout(self.left, 4)
        self.view = View()
        self.view.hit.connect(self.toggle)
        self.view.setToolTip("Click to play or pause")
        self.view.setCursor(Qt.PointingHandCursor)
        self.left.addWidget(self.view, 1)
        line = layout(QHBoxLayout, 8)
        self.clock = label("00:00.00", 12, TEXT, True)
        self.length = label("00:00.00", 12)
        self.slider = Seek(Qt.Horizontal)
        self.slider.drag = False
        self.slider.setCursor(Qt.PointingHandCursor)
        self.slider.jump.connect(self.seek)
        line.addWidget(self.clock)
        line.addWidget(self.slider, 1)
        line.addWidget(self.length)
        self.left.addLayout(line)
        controls = layout(QHBoxLayout, 6)
        self.play = button("Play", self.toggle, "play", True, "Play or pause (Space)")
        self.play.setMinimumWidth(85)
        self.replay = button("", self.restart, "restart", tip="Restart (R)")
        self.loop = button("Loop", lambda: None, "loop", tip="Automatically replay at the end")
        self.loop.setCheckable(True)
        self.loop.setChecked(True)
        self.full = button("", self.fullscreen, "full", tip="Fullscreen (F)")
        for b in [self.play, self.replay, self.loop]:
            controls.addWidget(b)
        controls.addStretch()
        controls.addWidget(self.full)
        self.left.addLayout(controls)
        self.right = layout(QVBoxLayout, 10)
        body.addLayout(self.right, 7)
        self.tabs = QButtonGroup(self)
        nav = layout(QHBoxLayout, 7)
        for i, (name, ic) in enumerate(
            [("Monitor", "live"), ("History", "history"), ("Analytics", "chart")]
        ):
            b = button(name, lambda checked=False, k=i: self.tab(k), ic)
            b.setCheckable(True)
            self.tabs.addButton(b, i)
            nav.addWidget(b, 1)
        self.right.addLayout(nav)
        self.pages = QStackedWidget()
        self.monitor = Monitor()
        self.history = History()
        self.stats = Stats()
        for w in (self.monitor, self.history, self.stats):
            self.pages.addWidget(w)
        self.monitor.selected.connect(self.inspect)
        self.history.selected.connect(self.inspect)
        self.right.addWidget(self.pages, 1)
        self.tab(0)
        self.status = label(
            "Select Open video to analyze a recording on this computer.", 13, GOLD
        )
        self.status.setWordWrap(True)
        self.status.setMinimumWidth(0)
        self.right.addWidget(self.status)
        self.shortcuts = []
        for k, fn in [
            ("Space", self.toggle),
            ("R", self.restart),
            ("F", self.fullscreen),
            ("Esc", self.leavefull),
        ]:
            shortcut = QShortcut(QKeySequence(k), self)
            shortcut.activated.connect(fn)
            self.shortcuts.append(shortcut)
        QApplication.instance().focusChanged.connect(self.focus_changed)
        self.available(False)
        self.reload()

    def focus_changed(self, old, new):
        for shortcut in self.shortcuts:
            shortcut.setEnabled(not isinstance(new, QLineEdit))

    def available(self, yes):
        for b in [
            self.pdf,
            self.folder,
            self.play,
            self.replay,
            self.slider,
            self.loop,
        ]:
            b.setEnabled(yes)

    def reload(self, preferred=None):
        self.files.blockSignals(True)
        self.files.clear()
        index = 0
        for i, path in enumerate(eng.runs(ROOT)):
            try:
                meta = eng.read(path / "summary.json")
                name = meta.get("source", path.name + ".mp4")
                tag = path.parent.name.upper().replace("_", ".")
                when = dt.datetime.fromtimestamp((path / "summary.json").stat().st_mtime)
                short_name = name if len(name) < 21 else name[:17] + "…"
                self.files.addItem(f"{short_name}  ·  {tag}  ·  {when:%d %b %H:%M}", str(path))
                self.files.setItemData(self.files.count() - 1, str(path), Qt.ToolTipRole)
                if path == preferred:
                    index = self.files.count() - 1
            except Exception:
                continue
        self.files.setCurrentIndex(index)
        self.files.blockSignals(False)
        if self.files.count():
            self.switch(index)
        else:
            self.files.setPlaceholderText("No saved runs")

    def switch(self, index):
        if index < 0:
            return
        self.pause()
        path = Path(self.files.itemData(index))
        try:
            s = Session(path)
            cap = eng.open_video(path / "dashboard.mp4")
            if not s.n or s.fps <= 0 or not cap.read()[0]:
                cap.release()
                raise ValueError("The saved recording could not be decoded.")
        except Exception as e:
            QMessageBox.warning(self, "Cannot open session", str(e))
            self.files.blockSignals(True)
            self.files.setCurrentIndex(self.files.findData(str(self.s.path)) if self.s else -1)
            self.files.blockSignals(False)
            return
        if self.cap:
            self.cap.release()
        self.s, self.cap = s, cap
        self.index = -1
        self.history.load(s)
        self.monitor.s = self.stats.s = s
        self.stats.update()
        self.slider.setRange(0, s.n - 1)
        self.length.setText(stamp(s.duration))
        self.status.setText(
            s.notice
            + ("    •    OCR and region model unavailable" if s.summary.get("warning") else "")
        )
        self.status.setToolTip(s.summary.get("warning", ""))
        self.available(True)
        self.tab(0)
        self.seek(0)
        self.play.setFocus()

    def tab(self, i):
        self.tabs.button(i).setChecked(True)
        self.pages.setCurrentIndex(i)
        if hasattr(self, "body"):
            self.body.setStretch(
                0,
                5
                if self.s and self.s.bounds and self.s.bounds[2] > self.s.bounds[3] and i == 0
                else 4,
            )

    def show_folder(self):
        if self.s:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.s.path)))

    def fullscreen(self):
        if self.isFullScreen():
            self.showMaximized()
        else:
            self.showFullScreen()

    def leavefull(self):
        if self.isFullScreen():
            self.showMaximized()

    def pause(self):
        self.playing = False
        self.timer.stop()
        self.play.setText("Play")
        self.play.setIcon(icon("play", "#09201f"))

    def run(self):
        if self.s is None:
            return
        if self.index >= self.s.n - 1:
            self.seek(0)
        self.clock0 = time.perf_counter() - self.index / self.s.fps
        self.playing = True
        self.play.setText("Pause")
        self.play.setIcon(icon("pause", "#09201f"))
        self.timer.start(max(4, int(500 / self.s.fps)))

    def toggle(self):
        if self.playing:
            self.pause()
        else:
            self.run()

    def restart(self):
        if self.s:
            self.seek(0)
            self.run()

    def tick(self):
        if not self.playing or self.slider.drag:
            return
        target = int((time.perf_counter() - self.clock0) * self.s.fps)
        if target >= self.s.n:
            if self.loop.isChecked():
                self.restart()
            else:
                self.seek(self.s.n - 1)
                self.pause()
                self.play.setText("Replay")
        elif target != self.index:
            self.show_at(target)

    def seek(self, num):
        if self.s is None:
            return
        self.show_at(max(0, min(self.s.n - 1, num)), True)
        self.clock0 = time.perf_counter() - self.index / self.s.fps
        if not self.playing:
            self.play.setText("Play")

    def show_at(self, num, force=False):
        if force or num <= self.index or num - self.index > 8:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, num)
        else:
            for _ in range(num - self.index - 1):
                self.cap.grab()
        ok, bgr = self.cap.read()
        if not ok:
            self.pause()
            self.status.setText(
                f"Could not read video frame {num + 1}. Check the saved export."
            )
            return
        self.index = num
        if self.s.bounds and bgr.shape[:2] == (720, 1280):
            x, y, w, h = self.s.bounds
            bgr = bgr[y : y + h, x : x + w]
        self.view.img = image(bgr)
        self.view.update()
        self.monitor.frame = num + 1
        self.monitor.update()
        self.slider.setValue(num)
        self.clock.setText(stamp(num / self.s.fps))

    def inspect(self, k):
        self.pause()
        s = self.s
        r = s.rows[k]
        self.seek(int(r["frame_number"]) - 1)
        d = QDialog(self)
        d.setWindowTitle(f"Vehicle {ident(r)}")
        d.resize(min(860, self.width() - 60), min(590, self.height() - 60))
        box = QVBoxLayout(d)
        box.setContentsMargins(20, 18, 20, 18)
        box.addWidget(
            label(
                f"{r['vehicle_class']}   {ident(r)}     /     {r['direction'].title()}    ·    {stamp(float(r['timestamp_seconds']))}",
                20,
                TEXT,
                True,
            )
        )
        pair = layout(QHBoxLayout)

        def img_col(name, kind):
            col = layout()
            col.addWidget(label(name, 13, TEAL, True))
            pic = s.pic(r, kind)
            if pic is not None and not pic.isNull():
                view = View()
                view.img = pic
            else:
                view = label("No image captured")
                view.setAlignment(MID)
            col.addWidget(view, 1)
            return col

        pair.addLayout(img_col("Vehicle", "vehicles"), 2)
        plates = layout()
        for name, kind in (
            ("Original plate", "original"),
            ("Enhanced plate", "plates"),
        ):
            plates.addLayout(img_col(name, kind), 1)
        pair.addLayout(plates, 3)
        box.addLayout(pair, 1)
        box.addWidget(
            label(
                f"Region  {region(r)}     •     {s.kind}  {s.value(r)}"
                + ("     •     Above limit" if s.flag(r) else ""),
                17,
                RED if s.flag(r) else TEXT,
                True,
            )
        )
        box.addWidget(
            label(
                f"Region votes   {r['agreeing_frames'] or 0} of {r['scored_frames'] or 0}     /     Correction   {r['correction'] or '—'}     /     Frame   {r['frame_number']}",
                13,
            )
        )
        if r.get("plate_status") == "Review link":
            box.addWidget(
                label(
                    f"Check the plate from track #{r['plate_source_id']} at frame {r['best_frame']}. Possible ID change.",
                    13,
                    GOLD,
                )
            )
        if r.get("speed_note") and not s.seconds:
            box.addWidget(label("Speed withheld  /  " + r["speed_note"], 13, GOLD))
        box.addWidget(
            label(
                "Plate OCR    " + plate_ocr.caption(r) + "     /     Check the image before use",
                14,
                TEAL if r.get("ocr_text") else DIM,
                True,
            )
        )
        box.addWidget(label(s.notice, 13, GOLD))
        row = layout(QHBoxLayout)
        row.addStretch()
        row.addWidget(button("Close", d.reject))
        if r.get("best_frame"):
            row.addWidget(button("View plate frame", lambda: d.done(2)))
        row.addWidget(button("Replay crossing", d.accept, "play", True))
        box.addLayout(row)
        result = d.exec()
        if result == 2 and r.get("best_frame"):
            self.tab(0)
            self.pause()
            self.seek(int(r["best_frame"]) - 1)
        elif result == QDialog.Accepted:
            self.tab(0)
            self.seek(int(r["frame_number"]) - 1 - round(self.s.fps))
            self.run()

    def pdf_save(self):
        if not self.s:
            return
        self.pause()
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export report",
            str(self.s.path / "Traffic_report.pdf"),
            "PDF (*.pdf)",
        )
        if not path:
            return
        if not path.lower().endswith(".pdf"):
            path += ".pdf"
        try:
            report(self.s, path)
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        except Exception as e:
            QMessageBox.warning(self, "Report export failed", str(e))

    def choose(self):
        self.pause()
        file, _ = QFileDialog.getOpenFileName(
            self,
            "Choose source footage",
            str(ROOT / "videos"),
            "Videos (*.mp4 *.avi *.mkv *.mov *.m4v *.webm);;All files (*)",
        )
        if not file:
            return
        try:
            dialog = Setup(self, Path(file))
            if dialog.exec() == QDialog.Accepted:
                self.start_job(dialog.spec)
        except Exception as e:
            QMessageBox.warning(self, "Cannot analyze this video", str(e))

    def start_job(self, spec):
        if self.proc is not None:
            return
        name = re.sub(r"[^\w-]", "_", Path(spec["source"]).stem)[:45]
        self.out = (
            ROOT
            / "outputs"
            / "v6_2"
            / (name + "_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        )
        self.out.mkdir(parents=True)
        eng.dump(self.out / "job.json", spec)
        self.progress.setRange(0, 0)
        self.jobbar.show()
        self.jobnote.setText("Starting analysis…")
        self.job_start = time.monotonic()
        self.latest = {}
        self.pending = b""
        self.job_clock.start()
        self.open_btn.setEnabled(False)
        self.cancelled = False
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(ROOT))
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.logs)
        self.proc.finished.connect(self.complete)
        self.proc.errorOccurred.connect(self.proc_error)
        self.proc.start(
            sys.executable,
            [
                "-X",
                "utf8",
                "-u",
                "-m", "smart_traffic.engine",
                str(self.out / "job.json"),
            ],
        )

    def logs(self):
        if self.proc is None:
            return
        chunk = bytes(self.proc.readAllStandardOutput())
        with (self.out / "analysis.log").open("ab") as f:
            f.write(chunk)
        lines = (self.pending + chunk).split(b"\n")
        self.pending = lines.pop()
        for raw in lines:
            if not raw.startswith(b"@progress "):
                continue
            try:
                self.latest = json.loads(raw[10:])
            except ValueError:
                continue
            total = self.latest["total"]
            self.progress.setRange(0, max(0, total))
            self.progress.setValue(self.latest["done"])
        self.show_progress()

    def show_progress(self):
        if self.proc is None:
            return
        d = self.latest
        fields = [d.get("phase", "Starting")]
        if d.get("total"):
            fields += [f"{d['done']} / {d['total']}", f"{d['fps']:.1f} FPS"]
        fields.append(clock(time.monotonic() - self.job_start) + " elapsed")
        if d.get("eta") is not None:
            fields.append("Stage ETA " + clock(d["eta"]))
        if d.get("phase") not in (None, "Preparing", "Loading models"):
            fields.append(d.get("device", ""))
        if d.get("gpu") is not None:
            fields.append(f"GPU {d['gpu']}%")
        self.jobnote.setText("   ·   ".join(fields))

    def proc_error(self, error):
        if error == QProcess.FailedToStart:
            self.complete(1)

    def complete(self, code, *args):
        if self.proc is None:
            return
        self.logs()
        self.job_clock.stop()
        self.jobbar.hide()
        self.open_btn.setEnabled(True)
        self.proc.deleteLater()
        self.proc = None
        if self.cancelled:
            return
        if code or not (self.out / "summary.json").exists():
            log = self.out / "analysis.log"
            why = (
                log.read_text(encoding="utf8")[-540:]
                if log.exists()
                else "Could not start Python."
            )
            QMessageBox.warning(self, "Analysis failed", why + "\n\nLog file\n" + str(log))
            return
        self.reload(self.out)
        self.run()

    def abort(self):
        if self.proc is not None:
            self.cancelled = True
            self.proc.kill()

    def closeEvent(self, e):
        if self.proc is not None:
            if (
                QMessageBox.question(
                    self,
                    "Analysis running",
                    "Stop the active analysis and close the dashboard?",
                )
                != QMessageBox.Yes
            ):
                e.ignore()
                return
            proc = self.proc
            self.abort()
            proc.waitForFinished(3000)
        self.pause()
        if self.cap:
            self.cap.release()
        e.accept()


def main():
    cv2.setNumThreads(2)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = Dashboard()
    window.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
