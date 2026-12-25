"""Original RayLab OLED theme and reusable information popups / line icons."""
from pathlib import Path
from html import escape
from PySide6.QtCore import Qt, QPointF, QRectF, QSize
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF, QFont
from PySide6.QtWidgets import QWidget,QHBoxLayout,QLabel,QToolTip
ACCENT="#76b900"
ASSETS=Path(__file__).parent/"assets"
_CACHE={}

def icon(name,size=20,color=ACCENT):
    """Small hand-drawn RayLab line icons; no external icon dependencies."""
    key=(name,size,color)
    if key in _CACHE:return _CACHE[key]
    pix=QPixmap(size*2,size*2);pix.fill(Qt.GlobalColor.transparent)
    p=QPainter(pix);p.setRenderHint(QPainter.RenderHint.Antialiasing);p.scale(size*2/24,size*2/24)
    p.setPen(QPen(QColor(color),1.65,Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap,Qt.PenJoinStyle.RoundJoin))
    def line(a,b,c,d):p.drawLine(QPointF(a,b),QPointF(c,d))
    def poly(coords):p.drawPolyline(QPolygonF([QPointF(*x) for x in coords]))
    def rect(x,y,w,h,rad=1.5):p.drawRoundedRect(QRectF(x,y,w,h),rad,rad)
    def circle(x,y,r):p.drawEllipse(QPointF(x,y),r,r)
    if name=="cube":
        poly([(12,2.8),(21,8),(21,17),(12,22),(3,17),(3,8),(12,2.8)])
        poly([(3,8),(12,13),(21,8)]);line(12,13,12,22)
    elif name=="sphere":
        circle(12,12,9);p.drawEllipse(QRectF(7,3,10,18));line(3,12,21,12)
    elif name=="color":
        circle(12,12,9);circle(8,8,1.4);circle(15.5,8,1.4);circle(8,15,1.4);circle(15,15,1.4)
    elif name=="trash":
        rect(6,7,12,14);line(3,7,21,7);poly([(9,7),(9,3),(15,3),(15,7)]);line(10,10,10,17);line(14,10,14,17)
    elif name=="reset":
        p.drawArc(QRectF(4,4,16,16),40*16,295*16);poly([(4,4),(4,10),(10,10)])
    elif name=="chip":
        rect(6,6,12,12);rect(9,9,6,6)
        for a in (8,12,16):line(a,2,a,6);line(a,18,a,22);line(2,a,6,a);line(18,a,22,a)
    elif name=="rays":
        circle(12,12,2);line(12,2,12,7);line(12,17,12,22);line(2,12,7,12);line(17,12,22,12)
        for a,b,c,d in [(5,5,8,8),(16,16,19,19),(5,19,8,16),(16,8,19,5)]:line(a,b,c,d)
    elif name=="graph":
        poly([(3,3),(3,21),(21,21)]);poly([(5,16),(9,9),(13,13),(20,5)])
    elif name=="grid":
        for x in (3,13):
            for y in (3,13):rect(x,y,8,8)
    elif name=="display":
        rect(2,4,20,13);line(12,17,12,21);line(7,21,17,21)
    elif name=="speed":
        p.drawArc(QRectF(3,5,18,18),0,180*16);line(12,14,17,8);circle(12,14,1.1);line(5,14,19,14)
    elif name=="sliders":
        for y,x in ((5,8),(12,16),(19,10)):line(3,y,21,y);p.setBrush(QColor("#000000"));circle(x,y,2.5);p.setBrush(Qt.BrushStyle.NoBrush)
    elif name=="position":
        line(12,12,12,3);line(12,12,21,12);line(12,12,5,19);poly([(9,6),(12,3),(15,6)]);poly([(18,9),(21,12),(18,15)])
    elif name=="size":
        rect(4,4,16,16);poly([(7,12),(12,7),(17,12)]);poly([(7,12),(12,17),(17,12)])
    elif name=="light":
        circle(12,10,6);poly([(8,16),(9,20),(15,20),(16,16)]);line(10,22,14,22)
    elif name=="info":
        circle(12,12,9);line(12,11,12,17);circle(12,7,0.6)
    elif name=="eye":
        poly([(2,12),(6,6),(12,4),(18,6),(22,12),(18,18),(12,20),(6,18),(2,12)]);circle(12,12,3)
    else:
        circle(12,12,8);circle(12,12,2)
    p.end();pix.setDevicePixelRatio(2)
    value=QIcon(pix);_CACHE[key]=value;return value

def app_icon():
    return QIcon(str(ASSETS/"raylab.ico"))

def info_badge(description):
    """Visible circled i with rich tooltip (also accessible from keyboard)."""
    label=QLabel()
    label.setPixmap(icon("info",15,"#8d9b82").pixmap(15,15))
    label.setFixedSize(20,22);label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    msg="<div style='width:270px'><b style='color:#a9dd52'>Setting help</b><br/><br/>"+escape(description)+"</div>"
    label.setToolTip(msg);label.setToolTipDuration(12000)
    label.setAccessibleName("Setting help: "+description)
    label.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    return label

def form_label(text,key,description):
    row=QWidget();lay=QHBoxLayout(row);lay.setContentsMargins(0,0,0,0);lay.setSpacing(5)
    sym=QLabel();sym.setPixmap(icon(key,17).pixmap(17,17));sym.setFixedWidth(18)
    lay.addWidget(sym);lab=QLabel(text);lab.setToolTip(description);lay.addWidget(lab);lay.addWidget(info_badge(description));lay.addStretch()
    return row

def control_row(control,key,description):
    row=QWidget();lay=QHBoxLayout(row);lay.setContentsMargins(0,0,0,0);lay.setSpacing(6)
    sym=QLabel();sym.setPixmap(icon(key,17).pixmap(17,17));sym.setFixedWidth(18)
    lay.addWidget(sym);lay.addWidget(control,1);lay.addWidget(info_badge(description))
    control.setToolTip(description);return row

def button_icon(button,key,description):
    button.setIcon(icon(key,18));button.setIconSize(QSize(18,18));button.setToolTip(description)
    return button

OLED_STYLE="""
QWidget { background-color:#000000; color:#ffffff; font-size:13px; }
QMainWindow, QScrollArea, QScrollArea > QWidget > QWidget { background:#000000; }
QLabel { background:#000000; color:#ffffff; }
QTabWidget::pane { border:1px solid #293127; border-radius:6px; }
QTabBar::tab { background:#000000; color:#a7b2a2; padding:9px 7px; border-bottom:2px solid #252f23; }
QTabBar::tab:selected { color:#ffffff; border-bottom:2px solid #76b900; background:#0b1305; }
QTabBar::tab:hover { color:#a3d95b; }
QGroupBox { border:1px solid #293127; border-radius:7px; margin-top:17px; padding:14px 9px 9px 9px; font-weight:600; }
QGroupBox::title { subcontrol-origin:margin; left:12px; padding:0 6px; background:#000000; color:#a3d95b; }
QPushButton,QComboBox,QDoubleSpinBox,QSpinBox { background:#000000; color:#ffffff; border:1px solid #394137; border-radius:5px; padding:6px 8px; min-height:21px; }
QPushButton:hover,QComboBox:hover,QDoubleSpinBox:hover,QSpinBox:hover { border-color:#76b900; background:#0a1105; }
QPushButton:pressed { border-color:#a5dc4e; background:#162600; }
QPushButton:disabled,QComboBox:disabled,QDoubleSpinBox:disabled,QSpinBox:disabled { color:#666666; border-color:#252525; }
QListWidget,QAbstractItemView,QLineEdit { background:#000000; color:#ffffff; border:1px solid #303830; selection-background-color:#172500; selection-color:#ffffff; }
QListWidget::item { padding:7px; }
QListWidget::item:selected { background:#152100; border-left:3px solid #76b900; }
QCheckBox { background:#000000; color:#ffffff; spacing:7px; }
QCheckBox::indicator { width:17px; height:17px; border:1px solid #657060; border-radius:4px; background:#000000; }
QCheckBox::indicator:checked { background:#76b900; border:1px solid #a4d94a; image:url("CHECK_PATH"); }
QCheckBox::indicator:hover { border-color:#a4d94a; }
QCheckBox:disabled { color:#777777; }
QCheckBox::indicator:disabled { background:#282c26; border-color:#353a32; }
QComboBox QAbstractItemView { background:#000000; color:#ffffff; }
QSlider::groove:horizontal { background:#303830; height:5px; border-radius:2px; }
QSlider::sub-page:horizontal { background:#76b900; border-radius:2px; }
QSlider::handle:horizontal { background:#a3d95b; width:14px; height:14px; border:1px solid #c5eb8c; margin:-5px 0; border-radius:7px; }
QSlider::handle:horizontal:disabled { background:#555555; }
QToolTip { background:#0b1008; color:#ffffff; border:1px solid #76b900; padding:8px; font-size:12px; }
QScrollBar:vertical { background:#000000; width:8px; margin:0; }
QScrollBar::handle:vertical { background:#33472b; min-height:24px; border-radius:4px; }
QScrollBar::handle:vertical:hover { background:#76b900; }
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical,QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical { height:0; background:#000000; }
""".replace("CHECK_PATH",(ASSETS/"check.png").as_posix())
