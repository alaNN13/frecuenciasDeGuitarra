"""
Sistema Inteligente de Detección de Notas Musicales
Interfaz gráfica de escritorio con Tkinter + Espectrograma + Cromagrama + OpenCV.

Instalación:
    python -m pip install numpy scipy matplotlib sounddevice reportlab music21 opencv-python

Ejecución:
    python interfaz_notas_musicales_3.py
"""

import os
import math
import time
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from datetime import datetime

import numpy as np
from scipy.io import wavfile
from scipy import signal

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Circle
import matplotlib.colors as mcolors
import matplotlib.image as mpimg

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import sounddevice as sd
except ImportError:
    sd = None

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet
except ImportError:
    SimpleDocTemplate = None

try:
    import music21
except ImportError:
    music21 = None


# ------------------------------------------------------------------
# Paletas de colores cálidos (Naranja + Ámbar + Amarillos + Rojizos + Grises + Blancos)
# ------------------------------------------------------------------
WARM_THEMES = {
    "Ámbar & Brasa": {
        "bg": "#161311",
        "panel": "#211D1A",
        "panel2": "#2D2723",
        "plot_bg": "#191513",
        "log_bg": "#110E0D",
        "orange": "#F57C00",
        "orange_hover": "#FF9100",
        "amber": "#FFB300",
        "yellow": "#FFD54F",
        "reddish": "#E53935",
        "terracotta": "#D84315",
        "white": "#FAF6F0",
        "muted": "#BDB3A8",
        "grid": "#3A332E",
        "selection": "#5C3414",
        "wave_line": "#F57C00",
        "cursor": "#FFD54F",
        "note_head": "#FFB300",
        "note_highlight": "#E53935",
        "accidental": "#FF7043",
        "clef": "#F57C00",
        "staff_line": "#F2ECE4",
        "ledger_line": "#9E948B",
        "chroma_cmap": "inferno",
    },
    "Terracota & Sol": {
        "bg": "#191312",
        "panel": "#251C1A",
        "panel2": "#332623",
        "plot_bg": "#1C1514",
        "log_bg": "#120D0C",
        "orange": "#F57C00",
        "orange_hover": "#FF8F00",
        "amber": "#FFA000",
        "yellow": "#FFE082",
        "reddish": "#D84315",
        "terracotta": "#BF360C",
        "white": "#FFFDF9",
        "muted": "#C7B8B2",
        "grid": "#40312E",
        "selection": "#642B18",
        "wave_line": "#FF7043",
        "cursor": "#FFE082",
        "note_head": "#F57C00",
        "note_highlight": "#FFCA28",
        "accidental": "#EF5350",
        "clef": "#FFB300",
        "staff_line": "#FAF3EB",
        "ledger_line": "#A69690",
        "chroma_cmap": "afmhot",
    },
    "Oro & Grafito Cálido": {
        "bg": "#171716",
        "panel": "#222120",
        "panel2": "#2F2D2B",
        "plot_bg": "#1B1A19",
        "log_bg": "#121110",
        "orange": "#F57C00",
        "orange_hover": "#FFA000",
        "amber": "#FFCA28",
        "yellow": "#FFF176",
        "reddish": "#C62828",
        "terracotta": "#E65100",
        "white": "#FFFFFF",
        "muted": "#B8B3AD",
        "grid": "#3B3936",
        "selection": "#593A14",
        "wave_line": "#FFB300",
        "cursor": "#FFF176",
        "note_head": "#F57C00",
        "note_highlight": "#E53935",
        "accidental": "#FF8A65",
        "clef": "#FFCA28",
        "staff_line": "#F5F3F0",
        "ledger_line": "#99948E",
        "chroma_cmap": "hot",
    },
    "Carmesí & Marfil": {
        "bg": "#1A1212",
        "panel": "#261A1A",
        "panel2": "#352424",
        "plot_bg": "#1D1414",
        "log_bg": "#130D0D",
        "orange": "#F57C00",
        "orange_hover": "#FF9800",
        "amber": "#FFB74D",
        "yellow": "#FFF59D",
        "reddish": "#E53935",
        "terracotta": "#AD1457",
        "white": "#FAF3EB",
        "muted": "#C9B9B9",
        "grid": "#422F2F",
        "selection": "#612525",
        "wave_line": "#F57C00",
        "cursor": "#FFF59D",
        "note_head": "#FFD54F",
        "note_highlight": "#FF5252",
        "accidental": "#FF8A80",
        "clef": "#F57C00",
        "staff_line": "#FAF3EB",
        "ledger_line": "#A89898",
        "chroma_cmap": "magma",
    },
}

NOTE_NAMES = ["Do", "Do♯", "Re", "Re♯", "Mi", "Fa",
              "Fa♯", "Sol", "Sol♯", "La", "La♯", "Si"]

# Índice diatónico dentro de una octava (Do=0, Re=1, Mi=2, Fa=3, Sol=4, La=5, Si=6)
DIATONIC_STEP_FROM_PC = [0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6]

SCALES_ORDER = ["ms_puntual", "ms", "s", "ns"]
SCALE_LABELS = {
    "ms_puntual": "Tiempo (ms - puntual) ⇅",
    "ms": "Tiempo (ms) ⇅",
    "s": "Tiempo (s) ⇅",
    "ns": "Tiempo (ns) ⇅",
}

ZOOM_OPTIONS = {
    "Todo": None,
    "0.5 s": 0.5,
    "1 s": 1.0,
    "2 s": 2.0,
    "5 s": 5.0,
    "10 s": 10.0,
}


def pitch_class_to_midi(pc, octave=4):
    """Convierte clase de altura (0..11) y octava a número MIDI."""
    return int((octave + 1) * 12 + pc)


def midi_to_freq(midi):
    """Convierte número MIDI a frecuencia en Hz."""
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def midi_to_treble_y(midi):
    """
    Convierte un número MIDI a su coordenada vertical diatónica exacta en clave de Sol:
      - Línea 1 (inferior): Mi4 (MIDI 64) -> y = 2.0
      - Espacio 1:          Fa4 (MIDI 65) -> y = 2.5
      - Línea 2:            Sol4 (MIDI 67) -> y = 3.0
      - Espacio 2:          La4 (MIDI 69) -> y = 3.5
      - Línea 3:            Si4 (MIDI 71) -> y = 4.0
      - Espacio 3:          Do5 (MIDI 72) -> y = 4.5
      - Línea 4:            Re5 (MIDI 74) -> y = 5.0
      - Espacio 4:          Mi5 (MIDI 76) -> y = 5.5
      - Línea 5 (superior): Fa5 (MIDI 77) -> y = 6.0
    """
    pc = int(midi) % 12
    octave = (int(midi) // 12) - 1
    diatonic_step = octave * 7 + DIATONIC_STEP_FROM_PC[pc]
    e4_step = 4 * 7 + 2  # Mi4 = paso 30
    return 2.0 + (diatonic_step - e4_step) * 0.5


def _load_treble_clef_rgba(hex_color):
    """
    Si existe 'clave_sol.png' o 'treble_clef.png' en el directorio del script,
    convierte su fondo claro en transparente y tiñe el trazo con `hex_color`.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(base_dir, "clave_sol.png"),
        os.path.join(base_dir, "treble_clef.png"),
    ]
    img_path = next((p for p in candidates if os.path.exists(p)), None)
    if img_path is None:
        return None

    try:
        raw = mpimg.imread(img_path)
        if raw.ndim == 2:
            gray = raw.astype(np.float32)
        else:
            rgb_in = raw[:, :, :3].astype(np.float32)
            gray = 0.299 * rgb_in[:, :, 0] + 0.587 * rgb_in[:, :, 1] + 0.114 * rgb_in[:, :, 2]
        if gray.max() > 1.0:
            gray = gray / 255.0

        alpha = np.clip(1.0 - gray, 0.0, 1.0)
        if raw.ndim == 3 and raw.shape[2] == 4:
            src_alpha = raw[:, :, 3].astype(np.float32)
            if src_alpha.max() > 1.0:
                src_alpha = src_alpha / 255.0
            alpha = np.minimum(alpha, src_alpha)

        r, g, b = mcolors.to_rgb(hex_color)
        rgba = np.zeros((gray.shape[0], gray.shape[1], 4), dtype=np.float32)
        rgba[:, :, 0] = r
        rgba[:, :, 1] = g
        rgba[:, :, 2] = b
        rgba[:, :, 3] = alpha
        return rgba
    except Exception:
        return None


def _draw_treble_clef(ax, x_center, y_g4, color):
    """
    Renderiza la Clave de Sol centrada sobre la segunda línea (Sol4 -> y_g4 = 3.0).
    Usa 'clave_sol.png' si está presente en la carpeta; de lo contrario dibuja una
    Clave de Sol vectorial mediante curvas cúbicas de Bézier con relación de aspecto corregida.
    """
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    fig_w, fig_h = ax.figure.get_size_inches()
    pos = ax.get_position()
    ax_w_in = max(fig_w * pos.width, 0.1)
    ax_h_in = max(fig_h * pos.height, 0.1)
    units_per_in_x = (xlim[1] - xlim[0]) / ax_w_in
    units_per_in_y = (ylim[1] - ylim[0]) / ax_h_in
    kx = units_per_in_x / units_per_in_y

    clef_rgba = _load_treble_clef_rgba(color)
    if clef_rgba is not None:
        h_px, w_px = clef_rgba.shape[:2]
        aspect_img = w_px / float(max(h_px, 1))
        total_h = 6.2
        total_w = total_h * aspect_img * kx
        y_bottom_clef = y_g4 - 2.15
        y_top_clef = y_bottom_clef + total_h
        ax.imshow(
            clef_rgba,
            extent=[x_center - total_w / 2.0, x_center + total_w / 2.0,
                    y_bottom_clef, y_top_clef],
            aspect="auto",
            zorder=4,
            interpolation="bilinear"
        )
        return

    def pt(u, v):
        return (x_center + u * kx, y_g4 + v)

    # Trazado Bézier cúbico de la Clave de Sol:
    # 1) Espiral interior envolviendo Sol4 (v = 0.0)
    # 2) Curva inferior sobre Mi4 (v = -1.0) y ascenso izquierdo
    # 3) Bucle superior por encima de Fa5 (v = +3.0)
    # 4) Asta vertical descendente hasta el remate inferior
    vertices = [
        pt(0.06, 0.06),     # Inicio en el corazón de la espiral (Sol4)
        pt(0.42, 0.42),     # Control 1: sube hacia derecha
        pt(0.58, -0.22),    # Control 2: baja por derecha
        pt(0.04, -0.88),    # Punto bajo de la panza (cerca de Mi4)
        pt(-0.66, -0.82),   # Control 1: curva izquierda inferior
        pt(-0.78, 0.35),    # Control 2: flanco izquierdo
        pt(-0.18, 1.25),    # Hombro izquierdo
        pt(0.36, 2.05),     # Control 1: ascenso al lazo superior
        pt(0.40, 3.65),     # Control 2: cima derecha del lazo
        pt(0.06, 3.85),     # Cúspide de la Clave de Sol
        pt(-0.24, 3.65),    # Control 1: giro superior izquierdo
        pt(-0.14, 2.10),    # Control 2: descenso del asta
        pt(0.02, 0.15),     # Cruce central por Sol4
        pt(0.14, -1.15),    # Control 1: tramo inferior del asta
        pt(0.16, -2.12),    # Control 2: base del asta
        pt(-0.14, -2.15),   # Gancho inferior
        pt(-0.34, -2.14),   # Control 1: vuelta del remate
        pt(-0.38, -1.86),   # Control 2: subida del remate
        pt(-0.24, -1.80),   # Final del gancho
    ]

    codes = [
        Path.MOVETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
    ]

    clef_path = Path(vertices, codes)
    patch = PathPatch(
        clef_path,
        facecolor="none",
        edgecolor=color,
        linewidth=2.3,
        capstyle="round",
        joinstyle="round",
        zorder=4,
    )
    ax.add_patch(patch)

    # Punto ornamental en el remate inferior de la clave
    dot = Circle(pt(-0.22, -1.82), radius=0.13, facecolor=color, edgecolor="none", zorder=5)
    dot.set_transform(
        matplotlib.transforms.Affine2D().scale(kx, 1.0).translate(
            *pt(-0.22, -1.82)
        ) + ax.transData
    )
    # Reemplazar centro antes de escalar para mantener círculo perfecto en pantalla
    dot.center = (0.0, 0.0)
    ax.add_patch(dot)


class MusicNotesApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sistema Inteligente de Detección de Notas Musicales")
        self.root.geometry("1320x910")
        self.root.minsize(1080, 760)

        self.current_theme_name = "Ámbar & Brasa"
        self.theme = WARM_THEMES[self.current_theme_name]
        self.root.configure(bg=self.theme["bg"])

        self.file_path = None
        self.sample_rate = None
        self.audio = None
        self.original_audio = None

        # Estado del flujo DSP -> Espectrograma & Cromagrama -> OpenCV
        self.dsp_done = False
        self.predictions_done = False
        self.spec_db = None
        self.spec_freqs = None
        self.spec_times = None
        self.chroma_matrix = None
        self.chroma_times = None
        self.chroma_octaves = None
        self.chroma_img_path = None

        # Navegación temporal sincronizada (Onda + Espectrograma + Cromagrama)
        self.view_start_s = 0.0
        self.view_window_s = None
        self.wave_cursor = None
        self.spec_cursor = None
        self.chroma_cursor = None

        # Navegación horizontal del Pentagrama Formal
        self.staff_offset = 0
        self.staff_page_size = 12
        self.selected_note_idx = None

        # Resultados y escalas de tiempo
        self.results = []
        self.current_scale = "ms_puntual"

        # Tooltip de señalización en cabecera de tabla
        self._header_tooltip = None
        self._header_tooltip_label = None

        # Estado de reproducción (Play / Pause / Stop)
        self.is_playing = False
        self.is_paused = False
        self.play_offset_samples = 0
        self.play_started_at = 0.0
        self._play_monitor_id = None

        self._configure_styles()
        self._build_ui()
        self._apply_theme(redraw_plots=False)
        self._update_scroll_controls()
        self._update_staff_controls()
        self.log("Sistema iniciado con paleta cálida. Carga un WAV o usa la simulación de 440 Hz.")

    def _configure_styles(self):
        t = self.theme
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("TProgressbar",
                        troughcolor=t["panel2"],
                        background=t["orange"],
                        bordercolor=t["panel2"],
                        lightcolor=t["amber"],
                        darkcolor=t["terracotta"])

        style.configure("Treeview",
                        background=t["panel"],
                        foreground=t["white"],
                        fieldbackground=t["panel"],
                        rowheight=27,
                        borderwidth=0)
        style.configure("Treeview.Heading",
                        background=t["panel2"],
                        foreground=t["orange"],
                        font=("Segoe UI", 10, "bold"))
        style.map("Treeview.Heading",
                  background=[("active", t["grid"])],
                  foreground=[("active", t["yellow"])])
        style.map("Treeview",
                  background=[("selected", t["selection"])],
                  foreground=[("selected", t["yellow"])])

        style.configure("Horizontal.TScrollbar",
                        background=t["panel2"],
                        troughcolor=t["plot_bg"],
                        bordercolor=t["panel2"],
                        arrowcolor=t["orange"],
                        darkcolor=t["panel2"],
                        lightcolor=t["amber"])
        style.map("Horizontal.TScrollbar",
                  background=[("active", t["orange"]), ("pressed", t["amber"])])

        style.configure("TCombobox",
                        fieldbackground=t["panel2"],
                        background=t["panel2"],
                        foreground=t["white"],
                        arrowcolor=t["orange"],
                        bordercolor=t["grid"])
        style.map("TCombobox",
                  fieldbackground=[("readonly", t["panel2"])],
                  foreground=[("readonly", t["white"])])

        self.root.option_add("*TCombobox*Listbox.background", t["panel2"])
        self.root.option_add("*TCombobox*Listbox.foreground", t["white"])
        self.root.option_add("*TCombobox*Listbox.selectBackground", t["orange"])
        self.root.option_add("*TCombobox*Listbox.selectForeground", t["white"])

    def _build_ui(self):
        t = self.theme

        # Encabezado principal + Selector de combinación de colores cálidos
        self.header_frame = tk.Frame(self.root, bg=t["bg"], padx=22, pady=10)
        self.header_frame.pack(fill="x")

        title_col = tk.Frame(self.header_frame, bg=t["bg"])
        title_col.pack(side="left", fill="x", expand=True)
        self.title_col = title_col

        self.title_label = tk.Label(title_col, text="DETECCIÓN DE NOTAS MUSICALES",
                                    bg=t["bg"], fg=t["white"], font=("Segoe UI", 20, "bold"))
        self.title_label.pack(anchor="w")
        self.subtitle_label = tk.Label(
            title_col,
            text="DSP · Espectrograma · Cromagrama · Visión Artificial (OpenCV) & Notación Formal",
            bg=t["bg"], fg=t["orange"], font=("Segoe UI", 10)
        )
        self.subtitle_label.pack(anchor="w", pady=(3, 0))

        self.theme_frame = tk.Frame(self.header_frame, bg=t["panel"], padx=10, pady=6)
        self.theme_frame.pack(side="right", anchor="center")
        self.theme_lbl = tk.Label(self.theme_frame, text="Paleta cálida:",
                                  bg=t["panel"], fg=t["amber"],
                                  font=("Segoe UI", 9, "bold"))
        self.theme_lbl.pack(side="left", padx=(0, 6))

        self.theme_var = tk.StringVar(value=self.current_theme_name)
        self.theme_combo = ttk.Combobox(
            self.theme_frame,
            textvariable=self.theme_var,
            values=list(WARM_THEMES.keys()),
            state="readonly",
            width=18,
            font=("Segoe UI", 9)
        )
        self.theme_combo.pack(side="left")
        self.theme_combo.bind("<<ComboboxSelected>>", self._on_theme_changed)

        # Barra superior de archivo y reproducción
        self.top_frame = tk.Frame(self.root, bg=t["panel"], padx=14, pady=10)
        self.top_frame.pack(fill="x", padx=20, pady=(0, 10))

        self.file_label = tk.Label(self.top_frame, text="Ningún archivo seleccionado",
                                   bg=t["panel"], fg=t["muted"], anchor="w",
                                   font=("Segoe UI", 10), width=40)
        self.file_label.pack(side="left", fill="x", expand=True, padx=(0, 10))

        self.load_btn = self._button(self.top_frame, "Cargar WAV", self.load_wav,
                                     color=t["orange"], fg=t["white"])
        self.load_btn.pack(side="left", padx=4)

        self.sim_btn = self._button(self.top_frame, "Simular 440 Hz", self.simulate_tone,
                                    color=t["amber"], fg=t["bg"])
        self.sim_btn.pack(side="left", padx=4)

        self.play_button = self._button(self.top_frame, "Reproducir", self.toggle_play_pause,
                                        color=t["orange"], fg=t["white"])
        self.play_button.pack(side="left", padx=4)

        self.stop_button = self._button(self.top_frame, "Detener", self.stop_audio,
                                        color=t["reddish"], fg=t["white"], state="disabled")
        self.stop_button.pack(side="left", padx=4)

        # Cuerpo principal
        self.body_frame = tk.Frame(self.root, bg=t["bg"])
        self.body_frame.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        self.body_frame.columnconfigure(0, weight=3)
        self.body_frame.columnconfigure(1, weight=2)
        self.body_frame.rowconfigure(0, weight=1)
        self.body_frame.rowconfigure(1, weight=1)

        # Panel izquierdo: Gráficas (Onda, Espectrograma, Cromagrama, Pentagrama)
        self.plot_panel = tk.Frame(self.body_frame, bg=t["panel"], padx=10, pady=10)
        self.plot_panel.grid(row=0, column=0, rowspan=2, sticky="nsew", padx=(0, 10))

        self.plot_header = tk.Frame(self.plot_panel, bg=t["panel"])
        self.plot_header.pack(fill="x")
        self.plot_title_lbl = tk.Label(
            self.plot_header,
            text="SEÑAL, ESPECTROGRAMA, CROMAGRAMA Y PARTITURA",
            bg=t["panel"], fg=t["orange"], font=("Segoe UI", 11, "bold")
        )
        self.plot_title_lbl.pack(side="left")

        self.range_label = tk.Label(self.plot_header, text="0.00 s – 0.00 s / 0.00 s",
                                    bg=t["panel"], fg=t["yellow"], font=("Consolas", 9))
        self.range_label.pack(side="right")

        self.figure = Figure(figsize=(7.4, 7.6), dpi=100, facecolor=t["panel"])
        gs = self.figure.add_gridspec(4, 1, height_ratios=[1.0, 1.15, 1.15, 1.35])
        self.ax_wave = self.figure.add_subplot(gs[0])
        self.ax_spec = self.figure.add_subplot(gs[1])
        self.ax_chroma = self.figure.add_subplot(gs[2])
        self.ax_staff = self.figure.add_subplot(gs[3])

        self._style_axes(self.ax_wave, "Forma de onda", "Tiempo (s)", "Amplitud")
        self._style_axes(self.ax_spec, "Espectrograma (STFT - Frecuencia vs. Tiempo)", "Tiempo (s)", "Frec. (Hz)")
        self._style_axes(self.ax_chroma, "Cromagrama (12 clases de altura)", "Tiempo (s)", "Nota")
        self._style_staff_axes(self.ax_staff, "Pentagrama (Notación Formal - Clave de Sol)")

        self.figure.tight_layout(pad=1.35)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.plot_panel)
        canvas_widget = self.canvas.get_tk_widget()
        canvas_widget.pack(fill="both", expand=True, pady=(6, 4))
        canvas_widget.bind("<MouseWheel>", self._on_canvas_wheel)

        # Barra de navegación 1: Onda + Espectrograma + Cromagrama
        self.nav_bar = tk.Frame(self.plot_panel, bg=t["panel2"], padx=8, pady=5)
        self.nav_bar.pack(fill="x", pady=(2, 3))

        self.nav_win_lbl = tk.Label(self.nav_bar, text="Señal / Espectro:", bg=t["panel2"], fg=t["amber"],
                                    font=("Segoe UI", 8, "bold"))
        self.nav_win_lbl.pack(side="left", padx=(0, 4))

        self.zoom_var = tk.StringVar(value="Todo")
        self.zoom_combo = ttk.Combobox(
            self.nav_bar,
            textvariable=self.zoom_var,
            values=list(ZOOM_OPTIONS.keys()),
            state="readonly",
            width=7,
            font=("Segoe UI", 8)
        )
        self.zoom_combo.pack(side="left", padx=(0, 4))
        self.zoom_combo.bind("<<ComboboxSelected>>", self._on_zoom_selected)

        self.zoom_in_btn = self._small_button(self.nav_bar, "+", lambda: self._step_zoom(0.5))
        self.zoom_in_btn.pack(side="left", padx=2)
        self.zoom_out_btn = self._small_button(self.nav_bar, "−", lambda: self._step_zoom(2.0))
        self.zoom_out_btn.pack(side="left", padx=(2, 8))

        self.h_scrollbar = ttk.Scrollbar(
            self.nav_bar,
            orient="horizontal",
            style="Horizontal.TScrollbar",
            command=self._on_hscroll
        )
        self.h_scrollbar.pack(side="left", fill="x", expand=True)

        # Barra de navegación 2: Pentagrama Formal
        self.staff_nav_bar = tk.Frame(self.plot_panel, bg=t["panel2"], padx=8, pady=5)
        self.staff_nav_bar.pack(fill="x", pady=(0, 0))

        self.staff_nav_lbl = tk.Label(self.staff_nav_bar, text="Pentagrama:", bg=t["panel2"],
                                      fg=t["orange"], font=("Segoe UI", 8, "bold"))
        self.staff_nav_lbl.pack(side="left", padx=(0, 4))

        self.staff_size_var = tk.StringVar(value="12")
        self.staff_size_combo = ttk.Combobox(
            self.staff_nav_bar,
            textvariable=self.staff_size_var,
            values=["8", "12", "16", "24"],
            state="readonly",
            width=4,
            font=("Segoe UI", 8)
        )
        self.staff_size_combo.pack(side="left", padx=(0, 4))
        self.staff_size_combo.bind("<<ComboboxSelected>>", self._on_staff_size_changed)

        self.staff_prev_btn = self._small_button(self.staff_nav_bar, "◄", lambda: self._step_staff(-1))
        self.staff_prev_btn.pack(side="left", padx=2)
        self.staff_next_btn = self._small_button(self.staff_nav_bar, "►", lambda: self._step_staff(1))
        self.staff_next_btn.pack(side="left", padx=(2, 6))

        self.staff_scrollbar = ttk.Scrollbar(
            self.staff_nav_bar,
            orient="horizontal",
            style="Horizontal.TScrollbar",
            command=self._on_staff_scroll
        )
        self.staff_scrollbar.pack(side="left", fill="x", expand=True, padx=(0, 8))

        self.staff_range_label = tk.Label(self.staff_nav_bar, text="Notas 0–0 / 0",
                                          bg=t["panel2"], fg=t["white"], font=("Consolas", 8))
        self.staff_range_label.pack(side="right")

        # Panel superior derecho: Controles de procesamiento
        self.controls_frame = tk.Frame(self.body_frame, bg=t["panel"], padx=14, pady=12)
        self.controls_frame.grid(row=0, column=1, sticky="nsew", pady=(0, 10))
        self.proc_title_lbl = tk.Label(self.controls_frame, text="PROCESAMIENTO",
                                       bg=t["panel"], fg=t["orange"],
                                       font=("Segoe UI", 11, "bold"))
        self.proc_title_lbl.pack(anchor="w", pady=(0, 10))

        self.dsp_button = self._button(self.controls_frame, "1. Generar Espectrograma y Cromagrama (DSP)",
                                       self.run_dsp, state="disabled",
                                       color=t["orange"], fg=t["white"])
        self.dsp_button.pack(fill="x", pady=4)

        self.predict_button = self._button(self.controls_frame, "2. Detectar notas (OpenCV)",
                                           self.run_opencv_detection, state="disabled",
                                           color=t["amber"], fg=t["bg"])
        self.predict_button.pack(fill="x", pady=4)

        self.report_button = tk.Menubutton(
            self.controls_frame,
            text="Exportar reporte PDF (ms - puntual)  ▾",
            bg=t["terracotta"],
            fg=t["white"],
            activebackground=t["orange"],
            activeforeground=t["white"],
            disabledforeground="#777777",
            state="disabled",
            relief="flat",
            bd=0,
            padx=12,
            pady=9,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2"
        )
        self.report_menu = tk.Menu(
            self.report_button,
            tearoff=0,
            bg=t["panel2"],
            fg=t["white"],
            activebackground=t["orange"],
            activeforeground=t["white"],
            font=("Segoe UI", 9)
        )
        self.report_menu.add_command(
            label="Exportar en ms - puntual (Por defecto)",
            command=lambda: self.export_pdf("ms_puntual")
        )
        self.report_menu.add_command(
            label="Exportar en ms",
            command=lambda: self.export_pdf("ms")
        )
        self.report_menu.add_command(
            label="Exportar en s",
            command=lambda: self.export_pdf("s")
        )
        self.report_menu.add_command(
            label="Exportar en ns",
            command=lambda: self.export_pdf("ns")
        )
        self.report_button.configure(menu=self.report_menu)
        self.report_button.pack(fill="x", pady=4)

        self.progress = ttk.Progressbar(self.controls_frame, mode="indeterminate")
        self.progress.pack(fill="x", pady=(12, 5))
        self.status_label = tk.Label(self.controls_frame, text="Estado: esperando audio",
                                     bg=t["panel"], fg=t["muted"], anchor="w",
                                     font=("Segoe UI", 9))
        self.status_label.pack(fill="x", pady=(3, 0))
        self.metrics_label = tk.Label(self.controls_frame, text="Frecuencia: -- Hz\nNota: --",
                                      bg=t["panel"], fg=t["white"], justify="left",
                                      anchor="w", font=("Segoe UI", 12, "bold"))
        self.metrics_label.pack(fill="x", pady=(14, 0))

        # Panel inferior derecho: Tabla de resultados
        self.results_frame = tk.Frame(self.body_frame, bg=t["panel"], padx=10, pady=10)
        self.results_frame.grid(row=1, column=1, sticky="nsew")
        self.results_title_lbl = tk.Label(self.results_frame, text="NOTAS DETECTADAS",
                                          bg=t["panel"], fg=t["orange"],
                                          font=("Segoe UI", 11, "bold"))
        self.results_title_lbl.pack(anchor="w")

        columns = ("time", "note", "freq")
        self.table = ttk.Treeview(self.results_frame, columns=columns,
                                  show="headings", height=6)
        self.table.heading("time", text=SCALE_LABELS[self.current_scale],
                           command=self.cycle_table_scale)
        self.table.heading("note", text="Nota")
        self.table.heading("freq", text="Frecuencia (Hz)")
        self.table.column("time", width=155, anchor="center")
        self.table.column("note", width=80, anchor="center")
        self.table.column("freq", width=110, anchor="center")
        self.table.pack(fill="both", expand=True, pady=(8, 0))

        # Señalización inteligente en cabecera "Tiempo" + sincronización al seleccionar fila
        self.table.bind("<Motion>", self._on_table_motion)
        self.table.bind("<Leave>", lambda e: self._hide_header_tooltip())
        self.table.bind("<<TreeviewSelect>>", self._on_table_select)

        # Monitor del sistema
        self.log_frame = tk.Frame(self.root, bg=t["panel"], padx=12, pady=8)
        self.log_frame.pack(fill="x", padx=20, pady=(0, 12))
        self.log_title_lbl = tk.Label(self.log_frame, text="MONITOR DEL SISTEMA",
                                      bg=t["panel"], fg=t["orange"],
                                      font=("Segoe UI", 9, "bold"))
        self.log_title_lbl.pack(anchor="w")
        self.log_text = tk.Text(self.log_frame, height=4, bg=t["log_bg"], fg=t["yellow"],
                                insertbackground=t["white"], relief="flat",
                                font=("Consolas", 9), wrap="word")
        self.log_text.pack(fill="x", pady=(5, 0))
        self.log_text.configure(state="disabled")

    def _button(self, parent, text, command, color, fg, state="normal"):
        return tk.Button(parent, text=text, command=command, bg=color, fg=fg,
                         activebackground=self.theme["orange_hover"], activeforeground=fg,
                         disabledforeground="#777777", state=state,
                         relief="flat", bd=0, padx=12, pady=9,
                         font=("Segoe UI", 9, "bold"), cursor="hand2")

    def _small_button(self, parent, text, command):
        t = self.theme
        return tk.Button(parent, text=text, command=command, bg=t["grid"], fg=t["white"],
                         activebackground=t["orange"], activeforeground=t["white"],
                         relief="flat", bd=0, width=2, pady=1,
                         font=("Segoe UI", 8, "bold"), cursor="hand2")

    # ------------------------------------------------------------------
    # Cambio dinámico de paleta cálida
    # ------------------------------------------------------------------
    def _on_theme_changed(self, _event=None):
        name = self.theme_var.get()
        if name in WARM_THEMES:
            self.current_theme_name = name
            self.theme = WARM_THEMES[name]
            self._configure_styles()
            self._apply_theme(redraw_plots=True)
            self.log(f"Combinación de colores cálidos cambiada a: {name}")

    def _apply_theme(self, redraw_plots=True):
        t = self.theme
        self.root.configure(bg=t["bg"])
        self.header_frame.configure(bg=t["bg"])
        self.title_col.configure(bg=t["bg"])
        self.title_label.configure(bg=t["bg"], fg=t["white"])
        self.subtitle_label.configure(bg=t["bg"], fg=t["orange"])

        self.theme_frame.configure(bg=t["panel"])
        self.theme_lbl.configure(bg=t["panel"], fg=t["amber"])

        self.top_frame.configure(bg=t["panel"])
        self.file_label.configure(bg=t["panel"], fg=t["white"] if self.audio is not None else t["muted"])
        self.load_btn.configure(bg=t["orange"], fg=t["white"], activebackground=t["orange_hover"])
        self.sim_btn.configure(bg=t["amber"], fg=t["bg"], activebackground=t["yellow"])
        self.play_button.configure(bg=t["orange"], fg=t["white"], activebackground=t["orange_hover"])
        self.stop_button.configure(bg=t["reddish"], fg=t["white"], activebackground=t["terracotta"])

        self.body_frame.configure(bg=t["bg"])
        self.plot_panel.configure(bg=t["panel"])
        self.plot_header.configure(bg=t["panel"])
        self.plot_title_lbl.configure(bg=t["panel"], fg=t["orange"])
        self.range_label.configure(bg=t["panel"], fg=t["yellow"])

        self.nav_bar.configure(bg=t["panel2"])
        self.nav_win_lbl.configure(bg=t["panel2"], fg=t["amber"])
        self.zoom_in_btn.configure(bg=t["grid"], fg=t["white"], activebackground=t["orange"])
        self.zoom_out_btn.configure(bg=t["grid"], fg=t["white"], activebackground=t["orange"])

        self.staff_nav_bar.configure(bg=t["panel2"])
        self.staff_nav_lbl.configure(bg=t["panel2"], fg=t["orange"])
        self.staff_prev_btn.configure(bg=t["grid"], fg=t["white"], activebackground=t["orange"])
        self.staff_next_btn.configure(bg=t["grid"], fg=t["white"], activebackground=t["orange"])
        self.staff_range_label.configure(bg=t["panel2"], fg=t["white"])

        self.controls_frame.configure(bg=t["panel"])
        self.proc_title_lbl.configure(bg=t["panel"], fg=t["orange"])
        self.dsp_button.configure(bg=t["orange"], fg=t["white"], activebackground=t["orange_hover"])
        self.predict_button.configure(bg=t["amber"], fg=t["bg"], activebackground=t["yellow"])
        self.report_button.configure(bg=t["terracotta"], fg=t["white"], activebackground=t["orange"])
        self.report_menu.configure(bg=t["panel2"], fg=t["white"], activebackground=t["orange"])
        self.status_label.configure(bg=t["panel"], fg=t["amber"])
        self.metrics_label.configure(bg=t["panel"], fg=t["white"])

        self.results_frame.configure(bg=t["panel"])
        self.results_title_lbl.configure(bg=t["panel"], fg=t["orange"])

        self.log_frame.configure(bg=t["panel"])
        self.log_title_lbl.configure(bg=t["panel"], fg=t["orange"])
        self.log_text.configure(bg=t["log_bg"], fg=t["yellow"], insertbackground=t["white"])

        self.figure.set_facecolor(t["panel"])

        if redraw_plots:
            if self.audio is not None:
                self._plot_waveform()
            else:
                self.ax_wave.clear()
                self._style_axes(self.ax_wave, "Forma de onda", "Tiempo (s)", "Amplitud")

            if self.dsp_done and self.spec_db is not None:
                self._redraw_spectrogram()
            else:
                self.ax_spec.clear()
                self._style_axes(self.ax_spec, "Espectrograma (STFT - Frecuencia vs. Tiempo)", "Tiempo (s)", "Frec. (Hz)")

            if self.dsp_done and self.chroma_matrix is not None:
                self._redraw_chroma()
            else:
                self.ax_chroma.clear()
                self._style_axes(self.ax_chroma, "Cromagrama (12 clases de altura)", "Tiempo (s)", "Nota")

            self._render_staff(self.results)

    def _style_axes(self, ax, title, xlabel, ylabel):
        t = self.theme
        ax.set_facecolor(t["plot_bg"])
        ax.set_title(title, color=t["orange"], fontsize=9.5, loc="left", fontweight="bold")
        ax.set_xlabel(xlabel, color=t["white"], fontsize=7.5)
        ax.set_ylabel(ylabel, color=t["white"], fontsize=7.5)
        ax.tick_params(colors=t["muted"], labelsize=7.5)
        for spine in ax.spines.values():
            spine.set_color(t["grid"])
        ax.grid(True, color=t["grid"], linewidth=0.5, alpha=0.75)

    def _style_staff_axes(self, ax, title):
        t = self.theme
        ax.set_facecolor(t["plot_bg"])
        ax.set_title(title, color=t["orange"], fontsize=9.5, loc="left", fontweight="bold")
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_visible(False)

    def log(self, message):
        timestamp = datetime.now().strftime("%H:%M:%S")
        if hasattr(self, "log_text"):
            self.log_text.configure(state="normal")
            self.log_text.insert("end", f"[{timestamp}] {message}\n")
            self.log_text.see("end")
            self.log_text.configure(state="disabled")

    def _set_status(self, text, color=None):
        fg = color if color is not None else self.theme["muted"]
        self.status_label.configure(text=f"Estado: {text}", fg=fg)

    # ------------------------------------------------------------------
    # Navegación horizontal sincronizada y zoom (Onda + Espectrograma + Cromagrama)
    # ------------------------------------------------------------------
    def _get_audio_duration(self):
        if self.audio is None or not self.sample_rate:
            return 0.0
        return len(self.audio) / float(self.sample_rate)

    def _on_zoom_selected(self, _event=None):
        label = self.zoom_var.get()
        self.view_window_s = ZOOM_OPTIONS.get(label, None)
        self._apply_time_viewport()

    def _step_zoom(self, factor):
        duration = self._get_audio_duration()
        if duration <= 0:
            return
        current_win = self.view_window_s if self.view_window_s is not None else duration
        new_win = current_win * factor

        if new_win >= duration * 0.98:
            self.view_window_s = None
            self.view_start_s = 0.0
            self.zoom_var.set("Todo")
        else:
            new_win = max(0.1, new_win)
            center = self.view_start_s + current_win / 2.0
            self.view_window_s = new_win
            self.view_start_s = max(0.0, min(center - new_win / 2.0, duration - new_win))
            self.zoom_var.set(f"{new_win:.2f} s")

        self._apply_time_viewport()

    def _on_hscroll(self, action, *args):
        duration = self._get_audio_duration()
        if duration <= 0 or self.view_window_s is None or self.view_window_s >= duration:
            return

        max_start = max(0.0, duration - self.view_window_s)
        if action == "moveto":
            frac = float(args[0])
            self.view_start_s = np.clip(frac * duration, 0.0, max_start)
        elif action == "scroll":
            step_units = int(args[0])
            what = args[1] if len(args) > 1 else "units"
            step_s = (0.15 if what == "units" else 0.85) * self.view_window_s
            self.view_start_s = np.clip(self.view_start_s + step_units * step_s, 0.0, max_start)

        self._apply_time_viewport()

    def _on_canvas_wheel(self, event):
        duration = self._get_audio_duration()
        if duration <= 0:
            return
        if event.state & 0x0004:
            self._step_zoom(0.8 if event.delta > 0 else 1.25)
            return
        if self.view_window_s is None or self.view_window_s >= duration:
            return
        max_start = max(0.0, duration - self.view_window_s)
        direction = -1.0 if event.delta > 0 else 1.0
        self.view_start_s = np.clip(
            self.view_start_s + direction * 0.2 * self.view_window_s,
            0.0,
            max_start
        )
        self._apply_time_viewport()

    def _update_scroll_controls(self):
        duration = self._get_audio_duration()
        if duration <= 0:
            self.h_scrollbar.set(0.0, 1.0)
            self.range_label.configure(text="0.00 s – 0.00 s / 0.00 s")
            return

        if self.view_window_s is None or self.view_window_s >= duration:
            self.view_start_s = 0.0
            t_start, t_end = 0.0, duration
            self.h_scrollbar.set(0.0, 1.0)
        else:
            max_start = max(0.0, duration - self.view_window_s)
            self.view_start_s = float(np.clip(self.view_start_s, 0.0, max_start))
            t_start = self.view_start_s
            t_end = min(duration, t_start + self.view_window_s)
            self.h_scrollbar.set(t_start / duration, t_end / duration)

        self.range_label.configure(text=f"{t_start:.2f} s – {t_end:.2f} s / {duration:.2f} s")

    def _apply_time_viewport(self):
        duration = self._get_audio_duration()
        self._update_scroll_controls()
        if duration <= 0:
            return

        if self.view_window_s is None or self.view_window_s >= duration:
            t_start, t_end = 0.0, max(duration, 0.01)
        else:
            t_start = self.view_start_s
            t_end = min(max(duration, 0.01), t_start + self.view_window_s)

        self.ax_wave.set_xlim(t_start, t_end)
        self.ax_spec.set_xlim(t_start, t_end)
        self.ax_chroma.set_xlim(t_start, t_end)
        self.canvas.draw_idle()

    def _update_playback_cursors(self, time_s, visible=True):
        if self.wave_cursor is not None:
            self.wave_cursor.set_xdata([time_s, time_s])
            self.wave_cursor.set_visible(visible)
        if self.spec_cursor is not None:
            self.spec_cursor.set_xdata([time_s, time_s])
            self.spec_cursor.set_visible(visible)
        if self.chroma_cursor is not None:
            self.chroma_cursor.set_xdata([time_s, time_s])
            self.chroma_cursor.set_visible(visible)

    # ------------------------------------------------------------------
    # Navegación horizontal del Pentagrama Formal
    # ------------------------------------------------------------------
    def _on_staff_size_changed(self, _event=None):
        try:
            self.staff_page_size = int(self.staff_size_var.get())
        except ValueError:
            self.staff_page_size = 12
        self.staff_offset = 0
        self._update_staff_controls()
        if self.results:
            self._render_staff(self.results)

    def _step_staff(self, direction):
        total = len(self.results)
        if total <= self.staff_page_size:
            return
        max_offset = max(0, total - self.staff_page_size)
        step = max(1, self.staff_page_size // 2)
        self.staff_offset = int(np.clip(self.staff_offset + direction * step, 0, max_offset))
        self._update_staff_controls()
        self._render_staff(self.results)

    def _on_staff_scroll(self, action, *args):
        total = len(self.results)
        if total <= self.staff_page_size:
            return
        max_offset = max(0, total - self.staff_page_size)
        if action == "moveto":
            frac = float(args[0])
            self.staff_offset = int(np.clip(round(frac * total), 0, max_offset))
        elif action == "scroll":
            units = int(args[0])
            what = args[1] if len(args) > 1 else "units"
            step = 1 if what == "units" else max(1, self.staff_page_size // 2)
            self.staff_offset = int(np.clip(self.staff_offset + units * step, 0, max_offset))
        self._update_staff_controls()
        self._render_staff(self.results)

    def _update_staff_controls(self):
        total = len(self.results)
        if total == 0:
            self.staff_offset = 0
            self.staff_scrollbar.set(0.0, 1.0)
            self.staff_range_label.configure(text="Notas 0–0 / 0")
            return

        max_offset = max(0, total - self.staff_page_size)
        self.staff_offset = int(np.clip(self.staff_offset, 0, max_offset))
        end_idx = min(total, self.staff_offset + self.staff_page_size)

        self.staff_scrollbar.set(self.staff_offset / float(total), end_idx / float(total))
        self.staff_range_label.configure(text=f"Notas {self.staff_offset + 1}–{end_idx} / {total}")

    def _on_table_select(self, _event=None):
        sel = self.table.selection()
        if not sel or not self.results:
            return
        idx = self.table.index(sel[0])
        if idx < 0 or idx >= len(self.results):
            return

        self.selected_note_idx = idx
        item = self.results[idx]

        # Ajustar página del pentagrama para mostrar la nota seleccionada
        if idx < self.staff_offset or idx >= self.staff_offset + self.staff_page_size:
            max_offset = max(0, len(self.results) - self.staff_page_size)
            self.staff_offset = int(np.clip(idx - self.staff_page_size // 2, 0, max_offset))
            self._update_staff_controls()

        self._render_staff(self.results)

        # Sincronizar cursor y vista temporal en Onda, Espectrograma y Cromagrama
        t_s = item["time_s"]
        self._update_playback_cursors(t_s, visible=True)
        duration = self._get_audio_duration()
        if self.view_window_s is not None and self.view_window_s < duration:
            max_start = max(0.0, duration - self.view_window_s)
            self.view_start_s = float(np.clip(t_s - self.view_window_s / 2.0, 0.0, max_start))
            self._apply_time_viewport()
        else:
            self.canvas.draw_idle()

    def _reset_results(self):
        self.stop_audio(silent=True)
        self.dsp_done = False
        self.predictions_done = False
        self.spec_db = None
        self.spec_freqs = None
        self.spec_times = None
        self.spec_cursor = None
        self.chroma_matrix = None
        self.chroma_times = None
        self.chroma_octaves = None
        self.chroma_img_path = None
        self.chroma_cursor = None
        self.results = []
        self.selected_note_idx = None

        self.view_start_s = 0.0
        self.view_window_s = None
        self.zoom_var.set("Todo")

        self.staff_offset = 0
        self._update_staff_controls()

        for item in self.table.get_children():
            self.table.delete(item)

        self.dsp_button.configure(state="normal" if self.audio is not None else "disabled")
        self.predict_button.configure(state="disabled")
        self.report_button.configure(state="disabled")
        self.metrics_label.configure(text="Frecuencia: -- Hz\nNota: --")

        self.ax_spec.clear()
        self._style_axes(self.ax_spec, "Espectrograma (STFT - Frecuencia vs. Tiempo)", "Tiempo (s)", "Frec. (Hz)")
        self.ax_chroma.clear()
        self._style_axes(self.ax_chroma, "Cromagrama (12 clases de altura)", "Tiempo (s)", "Nota")
        self.ax_staff.clear()
        self._style_staff_axes(self.ax_staff, "Pentagrama (Notación Formal - Clave de Sol)")
        self._apply_time_viewport()

    # ------------------------------------------------------------------
    # Señalización inteligente en cabecera "Tiempo"
    # ------------------------------------------------------------------
    def _on_table_motion(self, event):
        region = self.table.identify_region(event.x, event.y)
        column = self.table.identify_column(event.x)

        if region == "heading" and column == "#1":
            self.table.configure(cursor="hand2")
            next_idx = (SCALES_ORDER.index(self.current_scale) + 1) % len(SCALES_ORDER)
            next_label = SCALE_LABELS[SCALES_ORDER[next_idx]].replace(" ⇅", "")
            self._show_header_tooltip(
                event.x_root + 12,
                event.y_root + 14,
                f"Clic para cambiar a {next_label}"
            )
        else:
            self._hide_header_tooltip()

    def _show_header_tooltip(self, x, y, text):
        t = self.theme
        if self._header_tooltip is not None:
            self._header_tooltip.geometry(f"+{x}+{y}")
            self._header_tooltip_label.configure(text=text, bg=t["panel2"], fg=t["yellow"])
            return
        tw = tk.Toplevel(self.root)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        self._header_tooltip_label = tk.Label(
            tw, text=text, bg=t["panel2"], fg=t["yellow"],
            relief="solid", borderwidth=1, padx=8, pady=4,
            font=("Segoe UI", 8, "bold")
        )
        self._header_tooltip_label.pack()
        self._header_tooltip = tw

    def _hide_header_tooltip(self):
        self.table.configure(cursor="")
        if self._header_tooltip is not None:
            self._header_tooltip.destroy()
            self._header_tooltip = None
            self._header_tooltip_label = None

    # ------------------------------------------------------------------
    # Carga y simulación de audio
    # ------------------------------------------------------------------
    def load_wav(self):
        path = filedialog.askopenfilename(
            title="Seleccionar archivo WAV",
            filetypes=[("Archivos WAV", "*.wav"), ("Todos los archivos", "*.*")]
        )
        if not path:
            return
        if os.path.splitext(path)[1].lower() != ".wav":
            messagebox.showerror("Formato no válido", "Selecciona un archivo con extensión .wav.")
            return
        try:
            sample_rate, raw_data = wavfile.read(path)
            if raw_data.size == 0:
                raise ValueError("El archivo no contiene muestras.")
            if np.issubdtype(raw_data.dtype, np.integer):
                info = np.iinfo(raw_data.dtype)
                scale = max(abs(info.min), info.max)
                if raw_data.ndim == 2:
                    raw_data = raw_data.astype(np.float64).mean(axis=1)
                data = raw_data.astype(np.float64) / float(scale)
            else:
                if raw_data.ndim == 2:
                    raw_data = raw_data.astype(np.float64).mean(axis=1)
                data = raw_data.astype(np.float64)
                max_abs = np.max(np.abs(data))
                if max_abs > 1.0:
                    data = data / max_abs

            if not np.all(np.isfinite(data)):
                raise ValueError("El archivo contiene valores no válidos.")
            if sample_rate <= 0:
                raise ValueError("Frecuencia de muestreo no válida.")

            self.file_path = path
            self.sample_rate = int(sample_rate)
            self.audio = data
            self.original_audio = data.copy()
            self.file_label.configure(text=os.path.basename(path), fg=self.theme["white"])
            self._reset_results()
            self._set_status("audio cargado correctamente", self.theme["amber"])
            self.log(f"Archivo cargado: {path}")
            self.log(f"Frecuencia de muestreo: {self.sample_rate} Hz | Duración: {len(data)/self.sample_rate:.2f} s")
            self._plot_waveform()
        except Exception as exc:
            messagebox.showerror("No se pudo cargar el audio", str(exc))
            self.log(f"Error al cargar WAV: {exc}")

    def simulate_tone(self):
        self.sample_rate = 44100
        duration = 2.0
        t = np.arange(int(self.sample_rate * duration)) / self.sample_rate
        self.audio = 0.7 * np.sin(2 * np.pi * 440.0 * t)
        self.original_audio = self.audio.copy()
        self.file_path = None
        self.file_label.configure(text="Simulación: tono puro de 440 Hz (La4)", fg=self.theme["amber"])
        self._reset_results()
        self._set_status("tono de prueba generado", self.theme["amber"])
        self.log("Se generó un tono de prueba de 440 Hz (La4), duración 2 segundos.")
        self._plot_waveform()

    def _plot_waveform(self):
        if self.audio is None:
            return
        t = self.theme
        self.ax_wave.clear()
        self._style_axes(self.ax_wave, "Forma de onda", "Tiempo (s)", "Amplitud")
        step = max(1, len(self.audio) // 30000)
        times = np.arange(0, len(self.audio), step) / self.sample_rate
        self.ax_wave.plot(times, self.audio[::step], color=t["wave_line"], linewidth=0.85)
        current_s = self.play_offset_samples / self.sample_rate if self.sample_rate else 0.0
        self.wave_cursor = self.ax_wave.axvline(
            current_s, color=t["cursor"], linewidth=1.4, alpha=0.95,
            visible=(self.is_playing or self.is_paused), zorder=5
        )
        self.figure.tight_layout(pad=1.35)
        self._apply_time_viewport()

    # ------------------------------------------------------------------
    # Control de Reproducción: Play / Pause y Detener (Stop)
    # ------------------------------------------------------------------
    def toggle_play_pause(self):
        if self.audio is None:
            messagebox.showinfo("Sin audio", "Primero carga un archivo WAV o genera la simulación.")
            return
        if sd is None:
            messagebox.showwarning("Reproducción no disponible",
                                   "Instala sounddevice con:\npython -m pip install sounddevice")
            return

        if self.is_playing:
            elapsed = time.monotonic() - self.play_started_at
            self.play_offset_samples = min(
                len(self.audio),
                self.play_offset_samples + int(elapsed * self.sample_rate)
            )
            sd.stop()
            self.is_playing = False
            self.is_paused = True
            if self._play_monitor_id:
                self.root.after_cancel(self._play_monitor_id)
                self._play_monitor_id = None
            self.play_button.configure(text="Reanudar")
            self.stop_button.configure(state="normal")
            pause_s = self.play_offset_samples / self.sample_rate
            self._update_playback_cursors(pause_s, visible=True)
            self.canvas.draw_idle()
            self.log(f"Reproducción pausada en {pause_s:.2f} s.")
            return

        try:
            if self.play_offset_samples >= len(self.audio):
                self.play_offset_samples = 0

            segment = self.audio[self.play_offset_samples:].astype(np.float32)
            sd.stop()
            sd.play(segment, self.sample_rate)
            self.is_playing = True
            self.is_paused = False
            self.play_started_at = time.monotonic()

            self.play_button.configure(text="Pausar")
            self.stop_button.configure(state="normal")
            self.log("Reproducción en curso." if self.play_offset_samples == 0
                     else f"Reproducción reanudada desde {self.play_offset_samples / self.sample_rate:.2f} s.")
            self._schedule_playback_monitor()
        except Exception as exc:
            messagebox.showerror("Error de reproducción", str(exc))
            self.log(f"Error de reproducción: {exc}")

    def _schedule_playback_monitor(self):
        if not self.is_playing:
            return
        elapsed = time.monotonic() - self.play_started_at
        current_sample = self.play_offset_samples + int(elapsed * self.sample_rate)
        if current_sample >= len(self.audio):
            self.stop_audio(silent=True)
            self.log("Reproducción finalizada.")
        else:
            current_s = current_sample / self.sample_rate
            self._update_playback_cursors(current_s, visible=True)

            duration = self._get_audio_duration()
            if self.view_window_s is not None and self.view_window_s < duration:
                if current_s > self.view_start_s + self.view_window_s or current_s < self.view_start_s:
                    max_start = max(0.0, duration - self.view_window_s)
                    self.view_start_s = float(np.clip(current_s, 0.0, max_start))
                    self._apply_time_viewport()
                else:
                    self.canvas.draw_idle()
            else:
                self.canvas.draw_idle()

            self._play_monitor_id = self.root.after(75, self._schedule_playback_monitor)

    def stop_audio(self, silent=False):
        if sd is not None:
            try:
                sd.stop()
            except Exception:
                pass
        if self._play_monitor_id:
            self.root.after_cancel(self._play_monitor_id)
            self._play_monitor_id = None

        self.is_playing = False
        self.is_paused = False
        self.play_offset_samples = 0
        self.play_button.configure(text="Reproducir")
        self.stop_button.configure(state="disabled")
        self._update_playback_cursors(0.0, visible=False)
        self.canvas.draw_idle()
        if not silent:
            self.log("Reproducción detenida por completo.")

    # ------------------------------------------------------------------
    # Paso 1: DSP -> Espectrograma (STFT) + Cromagrama (imagen OpenCV)
    # ------------------------------------------------------------------
    def run_dsp(self):
        if self.audio is None:
            return
        self.dsp_button.configure(state="disabled")
        self.predict_button.configure(state="disabled")
        self.report_button.configure(state="disabled")
        self.progress.start(10)
        self._set_status("calculando STFT, espectrograma y cromagrama...", self.theme["orange"])
        self.log("Paso 1: Calculando STFT (espectrograma en dB) y cromagrama de 12 clases.")

        def work():
            try:
                nperseg = min(4096, len(self.audio))
                if nperseg < 32:
                    raise ValueError("El audio es demasiado corto para analizarse.")
                noverlap = int(nperseg * 0.75)
                freqs, times, zxx = signal.stft(
                    self.audio, fs=self.sample_rate, window="hann",
                    nperseg=nperseg, noverlap=noverlap
                )
                mag = np.abs(zxx)

                # Espectrograma en escala logarítmica (dB) hasta 4000 Hz
                max_freq_display = min(4000.0, self.sample_rate / 2.0)
                freq_mask = freqs <= max_freq_display
                spec_freqs = freqs[freq_mask]
                spec_mag = mag[freq_mask, :]
                spec_db = 20.0 * np.log10(np.maximum(spec_mag, 1e-7))

                # Proyección a Cromagrama de 12 clases de altura
                n_frames = mag.shape[1]
                chroma = np.zeros((12, n_frames), dtype=np.float64)
                octaves = np.full((12, n_frames), 4, dtype=int)
                peak_mag = np.zeros((12, n_frames), dtype=np.float64)

                valid_bins = np.where((freqs >= 55.0) & (freqs <= 2000.0))[0]
                for idx in valid_bins:
                    f = freqs[idx]
                    midi = int(round(69 + 12 * np.log2(f / 440.0)))
                    pc = midi % 12
                    octave = midi // 12 - 1
                    row_energy = mag[idx, :] ** 2
                    chroma[pc, :] += row_energy

                    stronger = mag[idx, :] > peak_mag[pc, :]
                    octaves[pc, stronger] = octave
                    peak_mag[pc, stronger] = mag[idx, stronger]

                max_per_frame = np.max(chroma, axis=0, keepdims=True)
                chroma_norm = np.where(max_per_frame > 1e-8,
                                       chroma / np.maximum(max_per_frame, 1e-8),
                                       0.0)

                img_path = os.path.join(tempfile.gettempdir(), "cromagrama_opencv.png")
                fig_tmp = Figure(figsize=(8, 3), dpi=120)
                ax_tmp = fig_tmp.add_axes([0, 0, 1, 1])
                ax_tmp.imshow(chroma_norm, aspect="auto", origin="lower", cmap="gray", vmin=0.0, vmax=1.0)
                ax_tmp.axis("off")
                fig_tmp.savefig(img_path, dpi=120)

                self.root.after(
                    0,
                    lambda: self._finish_dsp(spec_db, spec_freqs, times, chroma_norm, octaves, img_path)
                )
            except Exception as exc:
                self.root.after(0, lambda e=str(exc): self._dsp_error(e))

        threading.Thread(target=work, daemon=True).start()

    def _redraw_spectrogram(self):
        if self.spec_db is None or self.spec_freqs is None:
            return
        t = self.theme
        self.ax_spec.clear()
        self._style_axes(self.ax_spec, "Espectrograma (STFT - Frecuencia vs. Tiempo)", "Tiempo (s)", "Frec. (Hz)")
        duration = self._get_audio_duration()
        f_max = float(self.spec_freqs[-1]) if len(self.spec_freqs) > 0 else 4000.0
        vmax = float(np.max(self.spec_db))
        vmin = vmax - 75.0

        self.ax_spec.imshow(
            self.spec_db,
            aspect="auto",
            origin="lower",
            cmap=t["chroma_cmap"],
            vmin=vmin,
            vmax=vmax,
            extent=[0, max(duration, 0.01), 0.0, f_max]
        )

        current_s = self.play_offset_samples / self.sample_rate if self.sample_rate else 0.0
        self.spec_cursor = self.ax_spec.axvline(
            current_s,
            color=t["cursor"],
            linewidth=1.4,
            alpha=0.95,
            visible=(self.is_playing or self.is_paused),
            zorder=5
        )
        self.figure.tight_layout(pad=1.35)
        self._apply_time_viewport()

    def _redraw_chroma(self):
        if self.chroma_matrix is None:
            return
        t = self.theme
        self.ax_chroma.clear()
        self._style_axes(self.ax_chroma, "Cromagrama (STFT -> 12 clases de altura)", "Tiempo (s)", "Nota")
        duration = self._get_audio_duration()
        self.ax_chroma.imshow(
            self.chroma_matrix,
            aspect="auto",
            origin="lower",
            cmap=t["chroma_cmap"],
            extent=[0, max(duration, 0.01), -0.5, 11.5]
        )
        self.ax_chroma.set_yticks(range(12))
        self.ax_chroma.set_yticklabels(NOTE_NAMES, fontsize=6.8)

        current_s = self.play_offset_samples / self.sample_rate if self.sample_rate else 0.0
        self.chroma_cursor = self.ax_chroma.axvline(
            current_s,
            color=t["cursor"],
            linewidth=1.4,
            alpha=0.95,
            visible=(self.is_playing or self.is_paused),
            zorder=5
        )
        self.figure.tight_layout(pad=1.35)
        self._apply_time_viewport()

    def _finish_dsp(self, spec_db, spec_freqs, times, chroma_norm, octaves, img_path):
        self.progress.stop()
        self.spec_db = spec_db
        self.spec_freqs = spec_freqs
        self.spec_times = times
        self.chroma_matrix = chroma_norm
        self.chroma_times = times
        self.chroma_octaves = octaves
        self.chroma_img_path = img_path

        self._redraw_spectrogram()
        self._redraw_chroma()

        self.dsp_done = True
        self.dsp_button.configure(state="normal")
        self.predict_button.configure(state="normal")
        self._set_status("espectrograma y cromagrama listos · ejecuta OpenCV", self.theme["amber"])
        self.log("Espectrograma (dB) y cromagrama generados. Listo para análisis con OpenCV.")

    def _dsp_error(self, error):
        self.progress.stop()
        self.dsp_button.configure(state="normal")
        self._set_status("error durante DSP", self.theme["reddish"])
        self.log(f"Error DSP: {error}")
        messagebox.showerror("Error de procesamiento", error)

    # ------------------------------------------------------------------
    # Paso 2: Procesamiento de imagen del cromagrama con OpenCV
    # ------------------------------------------------------------------
    def run_opencv_detection(self):
        if not self.dsp_done or not self.chroma_img_path or not os.path.exists(self.chroma_img_path):
            messagebox.showinfo("Falta cromagrama", "Primero genera el espectrograma y cromagrama en el Paso 1.")
            return
        if cv2 is None:
            messagebox.showerror("Falta OpenCV",
                                 "Instala OpenCV con:\npython -m pip install opencv-python")
            return

        self.predict_button.configure(state="disabled")
        self.progress.start(10)
        self._set_status("analizando cromagrama con OpenCV...", self.theme["orange"])
        self.log("Paso 2: Procesando imagen del cromagrama con OpenCV (umbralizado, morfología y contornos).")

        def work():
            try:
                img = cv2.imread(self.chroma_img_path)
                if img is None:
                    raise ValueError("No se pudo leer la imagen del cromagrama con OpenCV.")

                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                blurred = cv2.GaussianBlur(gray, (5, 5), 0)
                _, thresh = cv2.threshold(blurred, 175, 255, cv2.THRESH_BINARY)

                kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1))
                cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_open)
                cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_close)

                contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                h_img, w_img = cleaned.shape
                duration = self._get_audio_duration()
                n_frames = self.chroma_octaves.shape[1]

                detected = []
                for cnt in contours:
                    x, y, w, h = cv2.boundingRect(cnt)
                    if w < 4:
                        continue

                    cy = y + h / 2.0
                    pc = int(np.clip(round((1.0 - (cy / h_img)) * 11.0), 0, 11))

                    t_start_s = (x / float(w_img)) * duration
                    frame_idx = int(np.clip(round((x / float(w_img)) * (n_frames - 1)), 0, n_frames - 1))
                    octave = int(self.chroma_octaves[pc, frame_idx])

                    midi = pitch_class_to_midi(pc, octave)
                    freq = midi_to_freq(midi)
                    note_label = f"{NOTE_NAMES[pc]}{octave}"

                    time_ns = int(round(t_start_s * 1_000_000_000))
                    detected.append({
                        "time_ns": time_ns,
                        "time_ms": round(t_start_s * 1000.0, 2),
                        "time_ms_puntual": int(round(t_start_s * 1000.0)),
                        "time_s": round(t_start_s, 3),
                        "note": note_label,
                        "freq": freq,
                        "midi": midi
                    })

                detected.sort(key=lambda item: item["time_ns"])
                compact = []
                for item in detected:
                    if not compact or item["note"] != compact[-1]["note"]:
                        compact.append(item)

                self.root.after(0, lambda: self._finish_prediction(compact))
            except Exception as exc:
                self.root.after(0, lambda e=str(exc): self._prediction_error(e))

        threading.Thread(target=work, daemon=True).start()

    def _finish_prediction(self, results):
        self.progress.stop()
        self.results = results
        self.staff_offset = 0
        self.selected_note_idx = 0 if results else None
        self._refresh_table()
        self._update_staff_controls()

        if results:
            first = results[0]
            self.metrics_label.configure(
                text=f"Primera nota: {first['note']}\nFrecuencia: {first['freq']:.2f} Hz"
            )
            self._set_status(f"OpenCV completado · {len(results)} notas detectadas", self.theme["amber"])
            self.log(f"OpenCV detectó {len(results)} notas con mapeo diatónico en Clave de Sol.")
            self._render_staff(results)
        else:
            self.metrics_label.configure(text="Frecuencia: -- Hz\nNota: no identificada")
            self._set_status("no se detectaron notas claras en el cromagrama", self.theme["reddish"])
            self.log("OpenCV no encontró contornos significativos en el cromagrama.")
            self.ax_staff.clear()
            self._style_staff_axes(self.ax_staff, "Pentagrama (Notación Formal - Clave de Sol)")
            self.canvas.draw_idle()

        self.predictions_done = True
        self.report_button.configure(state="normal")
        self.predict_button.configure(state="normal")

    # ------------------------------------------------------------------
    # Escalas de tiempo en Tabla y Exportación PDF
    # ------------------------------------------------------------------
    def _format_time_for_scale(self, item, scale):
        if scale == "ms_puntual":
            return f"{item['time_ms_puntual']}"
        if scale == "ms":
            return f"{item['time_ms']:.2f}"
        if scale == "s":
            return f"{item['time_s']:.3f}"
        return f"{item['time_ns']}"

    def cycle_table_scale(self):
        idx = (SCALES_ORDER.index(self.current_scale) + 1) % len(SCALES_ORDER)
        self.current_scale = SCALES_ORDER[idx]
        self.table.heading("time", text=SCALE_LABELS[self.current_scale])
        self._refresh_table()
        self._hide_header_tooltip()
        clean_name = SCALE_LABELS[self.current_scale].replace(" ⇅", "")
        self.log(f"Escala de tabla cambiada a: {clean_name}")

    def _refresh_table(self):
        for item in self.table.get_children():
            self.table.delete(item)
        for item in self.results:
            self.table.insert("", "end", values=(
                self._format_time_for_scale(item, self.current_scale),
                item["note"],
                f"{item['freq']:.2f}"
            ))

    def export_pdf(self, scale="ms_puntual"):
        if not self.predictions_done:
            messagebox.showinfo("Sin resultados", "Primero ejecuta la detección de notas.")
            return
        if SimpleDocTemplate is None:
            messagebox.showerror("Falta una biblioteca",
                                 "Instala reportlab con:\npython -m pip install reportlab")
            return

        scale_tag = scale if scale in SCALE_LABELS else "ms_puntual"
        clean_scale_label = SCALE_LABELS[scale_tag].replace(" ⇅", "")
        path = filedialog.asksaveasfilename(
            title=f"Guardar reporte ({scale_tag})",
            defaultextension=".pdf",
            filetypes=[("Documento PDF", "*.pdf")],
            initialfile=f"reporte_notas_{scale_tag}.pdf"
        )
        if not path:
            return
        try:
            doc = SimpleDocTemplate(path, pagesize=letter)
            styles = getSampleStyleSheet()
            story = [
                Paragraph("Sistema Inteligente de Detección de Notas Musicales", styles["Title"]),
                Spacer(1, 10),
                Paragraph(f"Fecha del análisis: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}",
                          styles["Normal"]),
                Paragraph(f"Archivo: {os.path.basename(self.file_path) if self.file_path else 'Simulación 440 Hz'}",
                          styles["Normal"]),
                Paragraph(f"Frecuencia de muestreo: {self.sample_rate} Hz | Escala exportada: {clean_scale_label}",
                          styles["Normal"]),
                Spacer(1, 14),
                Paragraph("Notas detectadas mediante Espectrograma + Cromagrama + OpenCV", styles["Heading2"])
            ]

            data = [[clean_scale_label, "Nota estimada", "Frecuencia (Hz)"]]
            for item in self.results:
                data.append([
                    self._format_time_for_scale(item, scale_tag),
                    item["note"],
                    f"{item['freq']:.2f}"
                ])
            if len(data) == 1:
                data.append(["-", "No identificada", "-"])

            table = Table(data, repeatRows=1, colWidths=[140, 160, 140])
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(self.theme["orange"])),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#FAF6F0")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]))
            story.extend([
                table,
                Spacer(1, 12),
                Paragraph("Nota: las notas fueron extraídas tras el análisis tiempo-frecuencia (STFT) "
                          "y visión artificial (OpenCV) sobre el cromagrama.",
                          styles["Italic"])
            ])
            doc.build(story)
            self.log(f"Reporte PDF ({clean_scale_label}) guardado en: {path}")
            messagebox.showinfo("Reporte generado", f"Se guardó el reporte en:\n{path}")
        except Exception as exc:
            messagebox.showerror("Error al generar PDF", str(exc))
            self.log(f"Error al generar PDF: {exc}")

    # ------------------------------------------------------------------
    # Renderizado de Pentagrama con Mapeo Diatónico Exacto y Clave de Sol
    # ------------------------------------------------------------------
    def _render_staff(self, results):
        self.ax_staff.clear()
        self._style_staff_axes(self.ax_staff, "Pentagrama (Notación Formal - Clave de Sol)")

        if not results:
            self.canvas.draw_idle()
            return

        start = self.staff_offset
        end = min(len(results), start + self.staff_page_size)
        visible_notes = results[start:end]

        rendered_music21 = False
        if music21 is not None:
            try:
                s = music21.stream.Stream()
                s.append(music21.clef.TrebleClef())
                s.append(music21.meter.TimeSignature("4/4"))

                for item in visible_notes:
                    if item.get("midi"):
                        n = music21.note.Note(item["midi"])
                        n.quarterLength = 1.0
                        s.append(n)

                tmp_dir = tempfile.gettempdir()
                img_path = os.path.join(tmp_dir, "m21_staff.png")
                s.write("musicxml.png", fp=img_path)

                if os.path.exists(img_path) or os.path.exists(img_path + ".png"):
                    actual_path = img_path if os.path.exists(img_path) else img_path + ".png"
                    img = mpimg.imread(actual_path)
                    self.ax_staff.imshow(img)
                    self.ax_staff.axis("off")
                    rendered_music21 = True
            except Exception as e:
                self.log(f"Nota: music21 usará el motor gráfico vectorial diatónico ({e}).")

        if not rendered_music21:
            self._draw_matplotlib_staff(visible_notes, start_index=start)

        self.figure.tight_layout(pad=1.35)
        self.canvas.draw_idle()

    def _draw_matplotlib_staff(self, visible_notes, start_index=0):
        t = self.theme
        ax = self.ax_staff
        ax.clear()
        self._style_staff_axes(ax, "Pentagrama (Notación Formal - Clave de Sol)")

        y_values = [midi_to_treble_y(it["midi"]) for it in visible_notes if it.get("midi")]
        min_y = min(y_values) if y_values else 2.0
        max_y = max(y_values) if y_values else 6.0

        y_bottom = min(-3.8, min_y - 2.3)
        y_top = max(8.2, max_y + 1.8)
        ax.set_xlim(0, 10)
        ax.set_ylim(y_bottom, y_top)

        # Las 5 líneas del pentagrama (Mi4=2, Sol4=3, Si4=4, Re5=5, Fa5=6)
        staff_lines = [2.0, 3.0, 4.0, 5.0, 6.0]
        for y in staff_lines:
            ax.plot([0.45, 9.65], [y, y], color=t["staff_line"], lw=1.15, zorder=1)

        # Barras de inicio y cierre del sistema
        ax.plot([0.45, 0.45], [2.0, 6.0], color=t["staff_line"], lw=2.0, zorder=2)
        ax.plot([9.65, 9.65], [2.0, 6.0], color=t["staff_line"], lw=2.0, zorder=2)

        # Clave de Sol anclada exactamente sobre la segunda línea (Sol4 -> y = 3.0)
        _draw_treble_clef(ax, x_center=0.92, y_g4=3.0, color=t["clef"])

        if not visible_notes:
            return

        count = len(visible_notes)
        if count == 1:
            x_positions = [3.2]
        else:
            x_positions = np.linspace(1.95, 9.15, count)

        for local_i, item in enumerate(visible_notes):
            midi = item.get("midi")
            if not midi:
                continue

            global_idx = start_index + local_i
            is_selected = (self.selected_note_idx == global_idx)
            y_pos = midi_to_treble_y(midi)
            x = x_positions[local_i]

            # Barra divisoria de compás cada 4 notas
            if local_i > 0 and local_i % 4 == 0:
                x_bar = (x_positions[local_i - 1] + x) / 2.0
                ax.plot([x_bar, x_bar], [2.0, 6.0], color=t["muted"], lw=0.9, alpha=0.65, zorder=1)

            # Líneas adicionales inferiores (Do4 = 1.0, La3 = 0.0, etc.)
            if y_pos <= 1.0:
                lowest_line = math.ceil(y_pos)
                for y_add in np.arange(1.0, lowest_line - 0.1, -1.0):
                    ax.plot([x - 0.24, x + 0.24], [y_add, y_add],
                            color=t["ledger_line"], lw=1.1, zorder=1)

            # Líneas adicionales superiores (La5 = 7.0, Do6 = 8.0, etc.)
            elif y_pos >= 7.0:
                highest_line = math.floor(y_pos)
                for y_add in np.arange(7.0, highest_line + 0.1, 1.0):
                    ax.plot([x - 0.24, x + 0.24], [y_add, y_add],
                            color=t["ledger_line"], lw=1.1, zorder=1)

            head_color = t["note_highlight"] if is_selected else t["note_head"]
            edge_color = t["white"] if is_selected else t["terracotta"]

            if is_selected:
                ax.plot(x, y_pos, "o", color=t["yellow"], markersize=14, alpha=0.35, zorder=3)

            ax.plot(x, y_pos, "o", markerfacecolor=head_color, markeredgecolor=edge_color,
                    markeredgewidth=1.1, markersize=8.0, zorder=5)

            if y_pos < 4.0:
                ax.plot([x + 0.075, x + 0.075], [y_pos, y_pos + 2.1],
                        color=head_color, lw=1.5, zorder=4)
            else:
                ax.plot([x - 0.075, x - 0.075], [y_pos, y_pos - 2.1],
                        color=head_color, lw=1.5, zorder=4)

            if "♯" in item["note"]:
                ax.text(x - 0.20, y_pos, "♯", color=t["accidental"], fontsize=10.5,
                        fontweight="bold", va="center", ha="right", zorder=6)

            label_y = min(y_bottom + 1.55, y_pos - 1.35) if y_pos <= 1.0 else (y_bottom + 1.55)
            ax.text(
                x, label_y, f"{item['note']}",
                color=t["yellow"] if is_selected else t["white"],
                fontsize=7.5, fontweight="bold",
                ha="center", va="top", rotation=28,
                bbox=dict(
                    boxstyle="round,pad=0.15",
                    facecolor=t["selection"] if is_selected else t["panel2"],
                    edgecolor=t["orange"] if is_selected else "none",
                    alpha=0.9
                ),
                zorder=6
            )

    def _prediction_error(self, error):
        self.progress.stop()
        self.predict_button.configure(state="normal")
        self._set_status("error al detectar notas", self.theme["reddish"])
        self.log(f"Error de detección: {error}")
        messagebox.showerror("Error de detección", error)


if __name__ == "__main__":
    root = tk.Tk()
    app = MusicNotesApp(root)
    root.mainloop()