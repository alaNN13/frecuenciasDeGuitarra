"""
Sistema Inteligente de Detección de Notas Musicales
Interfaz gráfica de escritorio con Tkinter + Cromagrama + OpenCV.

Instalación:
    python -m pip install numpy scipy matplotlib sounddevice reportlab music21 opencv-python

Ejecución:
    python interfaz_notas_musicales.py
"""

import os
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


BG = "#121212"
PANEL = "#1E1E1E"
PANEL2 = "#252525"
ORANGE = "#F57C00"
GREEN = "#66BB6A"
WHITE = "#F2F2F2"
MUTED = "#B0B0B0"
RED = "#EF5350"

NOTE_NAMES = ["Do", "Do♯", "Re", "Re♯", "Mi", "Fa",
              "Fa♯", "Sol", "Sol♯", "La", "La♯", "Si"]

SCALES_ORDER = ["ms_puntual", "ms", "s", "ns"]
SCALE_LABELS = {
    "ms_puntual": "Tiempo (ms - puntual)",
    "ms": "Tiempo (ms)",
    "s": "Tiempo (s)",
    "ns": "Tiempo (ns)",
}


def pitch_class_to_midi(pc, octave=4):
    """Convierte clase de altura (0..11) y octava a número MIDI."""
    return int((octave + 1) * 12 + pc)


def midi_to_freq(midi):
    """Convierte número MIDI a frecuencia en Hz."""
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


class MusicNotesApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sistema Inteligente de Detección de Notas Musicales")
        self.root.geometry("1280x850")
        self.root.minsize(1020, 700)
        self.root.configure(bg=BG)

        self.file_path = None
        self.sample_rate = None
        self.audio = None
        self.original_audio = None

        # Estado del flujo DSP -> Cromagrama -> OpenCV
        self.dsp_done = False
        self.predictions_done = False
        self.chroma_matrix = None
        self.chroma_times = None
        self.chroma_octaves = None
        self.chroma_img_path = None

        # Resultados y escalas de tiempo
        self.results = []
        self.current_scale = "ms_puntual"

        # Estado de reproducción (Play / Pause / Stop)
        self.is_playing = False
        self.is_paused = False
        self.play_offset_samples = 0
        self.play_started_at = 0.0
        self._play_monitor_id = None

        self._configure_styles()
        self._build_ui()
        self.log("Sistema iniciado. Carga un archivo WAV o usa la simulación de 440 Hz.")

    def _configure_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TProgressbar", troughcolor=PANEL2,
                        background=ORANGE, bordercolor=PANEL2,
                        lightcolor=ORANGE, darkcolor=ORANGE)
        style.configure("Treeview", background=PANEL, foreground=WHITE,
                        fieldbackground=PANEL, rowheight=27, borderwidth=0)
        style.configure("Treeview.Heading", background=PANEL2,
                        foreground=ORANGE, font=("Segoe UI", 10, "bold"))
        style.map("Treeview", background=[("selected", "#5A3516")],
                  foreground=[("selected", WHITE)])

    def _build_ui(self):
        header = tk.Frame(self.root, bg=BG, padx=22, pady=16)
        header.pack(fill="x")
        tk.Label(header, text="DETECCIÓN DE NOTAS MUSICALES",
                 bg=BG, fg=WHITE, font=("Segoe UI", 21, "bold")).pack(anchor="w")
        tk.Label(header, text="DSP · Cromagrama · Visión Artificial (OpenCV) & Notación Formal",
                 bg=BG, fg=ORANGE, font=("Segoe UI", 10)).pack(anchor="w", pady=(4, 0))

        top = tk.Frame(self.root, bg=PANEL, padx=14, pady=12)
        top.pack(fill="x", padx=20, pady=(0, 12))

        self.file_label = tk.Label(top, text="Ningún archivo seleccionado",
                                   bg=PANEL, fg=MUTED, anchor="w",
                                   font=("Segoe UI", 10), width=40)
        self.file_label.pack(side="left", fill="x", expand=True, padx=(0, 10))

        self._button(top, "Cargar WAV", self.load_wav).pack(side="left", padx=4)
        self._button(top, "Simular 440 Hz", self.simulate_tone,
                     color=GREEN, fg=BG).pack(side="left", padx=4)

        # Botón Play / Pause dinámico + Botón Stop independiente
        self.play_button = self._button(top, "Reproducir", self.toggle_play_pause)
        self.play_button.pack(side="left", padx=4)
        self.stop_button = self._button(top, "Detener", self.stop_audio,
                                        color=RED, fg=WHITE, state="disabled")
        self.stop_button.pack(side="left", padx=4)

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=20, pady=(0, 12))
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)
        body.rowconfigure(1, weight=1)

        self.plot_panel = tk.Frame(body, bg=PANEL, padx=10, pady=10)
        self.plot_panel.grid(row=0, column=0, rowspan=2, sticky="nsew", padx=(0, 10))
        tk.Label(self.plot_panel, text="VISUALIZACIÓN DE LA SEÑAL, CROMAGRAMA Y PARTITURA",
                 bg=PANEL, fg=ORANGE, font=("Segoe UI", 11, "bold")).pack(anchor="w")

        self.figure = Figure(figsize=(7.2, 7.0), dpi=100, facecolor=PANEL)
        self.ax_wave = self.figure.add_subplot(311)
        self.ax_chroma = self.figure.add_subplot(312)
        self.ax_staff = self.figure.add_subplot(313)

        self._style_axes(self.ax_wave, "Forma de onda", "Tiempo (s)", "Amplitud")
        self._style_axes(self.ax_chroma, "Cromagrama (12 clases de altura)", "Tiempo (s)", "Nota")
        self._style_staff_axes(self.ax_staff, "Pentagrama (Notación Formal)")

        self.figure.tight_layout(pad=2.0)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.plot_panel)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, pady=(8, 0))

        controls = tk.Frame(body, bg=PANEL, padx=14, pady=12)
        controls.grid(row=0, column=1, sticky="nsew", pady=(0, 10))
        tk.Label(controls, text="PROCESAMIENTO", bg=PANEL, fg=ORANGE,
                 font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 10))

        self.dsp_button = self._button(controls, "1. Generar Cromagrama (DSP)",
                                       self.run_dsp, state="disabled")
        self.dsp_button.pack(fill="x", pady=4)

        self.predict_button = self._button(controls, "2. Detectar notas (OpenCV)",
                                           self.run_opencv_detection, state="disabled",
                                           color=GREEN, fg=BG)
        self.predict_button.pack(fill="x", pady=4)

        # Botón con menú desplegable para exportar PDF en la escala elegida
        self.report_button = tk.Menubutton(
            controls,
            text="Exportar reporte PDF (ms - puntual)  ▾",
            bg=ORANGE,
            fg=WHITE,
            activebackground="#E06D00",
            activeforeground=WHITE,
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
            bg=PANEL2,
            fg=WHITE,
            activebackground=ORANGE,
            activeforeground=WHITE,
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

        self.progress = ttk.Progressbar(controls, mode="indeterminate")
        self.progress.pack(fill="x", pady=(12, 5))
        self.status_label = tk.Label(controls, text="Estado: esperando audio",
                                     bg=PANEL, fg=MUTED, anchor="w",
                                     font=("Segoe UI", 9))
        self.status_label.pack(fill="x", pady=(3, 0))
        self.metrics_label = tk.Label(controls, text="Frecuencia: -- Hz\nNota: --",
                                      bg=PANEL, fg=WHITE, justify="left",
                                      anchor="w", font=("Segoe UI", 12, "bold"))
        self.metrics_label.pack(fill="x", pady=(14, 0))

        results_frame = tk.Frame(body, bg=PANEL, padx=10, pady=10)
        results_frame.grid(row=1, column=1, sticky="nsew")
        tk.Label(results_frame, text="NOTAS DETECTADAS (Clic en Tiempo cambia escala)",
                 bg=PANEL, fg=ORANGE, font=("Segoe UI", 10, "bold")).pack(anchor="w")

        columns = ("time", "note", "freq")
        self.table = ttk.Treeview(results_frame, columns=columns,
                                  show="headings", height=6)
        self.table.heading("time", text=SCALE_LABELS[self.current_scale],
                           command=self.cycle_table_scale)
        self.table.heading("note", text="Nota")
        self.table.heading("freq", text="Frecuencia (Hz)")
        self.table.column("time", width=135, anchor="center")
        self.table.column("note", width=85, anchor="center")
        self.table.column("freq", width=115, anchor="center")
        self.table.pack(fill="both", expand=True, pady=(8, 0))

        log_frame = tk.Frame(self.root, bg=PANEL, padx=12, pady=8)
        log_frame.pack(fill="x", padx=20, pady=(0, 18))
        tk.Label(log_frame, text="MONITOR DEL SISTEMA",
                 bg=PANEL, fg=ORANGE, font=("Segoe UI", 9, "bold")).pack(anchor="w")
        self.log_text = tk.Text(log_frame, height=4, bg="#0C0C0C", fg=GREEN,
                                insertbackground=WHITE, relief="flat",
                                font=("Consolas", 9), wrap="word")
        self.log_text.pack(fill="x", pady=(5, 0))
        self.log_text.configure(state="disabled")

    def _button(self, parent, text, command, color=ORANGE, fg=WHITE, state="normal"):
        return tk.Button(parent, text=text, command=command, bg=color, fg=fg,
                         activebackground=color, activeforeground=fg,
                         disabledforeground="#777777", state=state,
                         relief="flat", bd=0, padx=12, pady=9,
                         font=("Segoe UI", 9, "bold"), cursor="hand2")

    def _style_axes(self, ax, title, xlabel, ylabel):
        ax.set_facecolor("#171717")
        ax.set_title(title, color=ORANGE, fontsize=10, loc="left")
        ax.set_xlabel(xlabel, color=WHITE, fontsize=8)
        ax.set_ylabel(ylabel, color=WHITE, fontsize=8)
        ax.tick_params(colors=MUTED, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#444444")
        ax.grid(True, color="#333333", linewidth=0.5, alpha=0.7)

    def _style_staff_axes(self, ax, title):
        ax.set_facecolor("#171717")
        ax.set_title(title, color=ORANGE, fontsize=10, loc="left")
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

    def _set_status(self, text, color=MUTED):
        self.status_label.configure(text=f"Estado: {text}", fg=color)

    def _reset_results(self):
        self.stop_audio(silent=True)
        self.dsp_done = False
        self.predictions_done = False
        self.chroma_matrix = None
        self.chroma_times = None
        self.chroma_octaves = None
        self.chroma_img_path = None
        self.results = []

        for item in self.table.get_children():
            self.table.delete(item)

        self.dsp_button.configure(state="normal" if self.audio is not None else "disabled")
        self.predict_button.configure(state="disabled")
        self.report_button.configure(state="disabled")
        self.metrics_label.configure(text="Frecuencia: -- Hz\nNota: --")

        self.ax_chroma.clear()
        self._style_axes(self.ax_chroma, "Cromagrama (12 clases de altura)", "Tiempo (s)", "Nota")
        self.ax_staff.clear()
        self._style_staff_axes(self.ax_staff, "Pentagrama (Notación Formal)")
        self.canvas.draw_idle()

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
            self.file_label.configure(text=os.path.basename(path), fg=WHITE)
            self._reset_results()
            self._set_status("audio cargado correctamente", GREEN)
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
        self.file_label.configure(text="Simulación: tono puro de 440 Hz (La4)", fg=GREEN)
        self._reset_results()
        self._set_status("tono de prueba generado", GREEN)
        self.log("Se generó un tono de prueba de 440 Hz (La4), duración 2 segundos.")
        self._plot_waveform()

    def _plot_waveform(self):
        if self.audio is None:
            return
        self.ax_wave.clear()
        self._style_axes(self.ax_wave, "Forma de onda", "Tiempo (s)", "Amplitud")
        duration = len(self.audio) / self.sample_rate
        step = max(1, len(self.audio) // 12000)
        times = np.arange(0, len(self.audio), step) / self.sample_rate
        self.ax_wave.plot(times, self.audio[::step], color=ORANGE, linewidth=0.8)
        self.ax_wave.set_xlim(0, max(duration, 0.01))
        self.figure.tight_layout(pad=2.0)
        self.canvas.draw_idle()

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

        # Si está reproduciendo -> Pausar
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
            self.log(f"Reproducción pausada en {self.play_offset_samples / self.sample_rate:.2f} s.")
            return

        # Iniciar o Reanudar desde play_offset_samples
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
            self._play_monitor_id = self.root.after(100, self._schedule_playback_monitor)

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
        if not silent:
            self.log("Reproducción detenida por completo.")

    # ------------------------------------------------------------------
    # Paso 1: DSP -> Cromagrama (y generación de imagen para OpenCV)
    # ------------------------------------------------------------------
    def run_dsp(self):
        if self.audio is None:
            return
        self.dsp_button.configure(state="disabled")
        self.predict_button.configure(state="disabled")
        self.report_button.configure(state="disabled")
        self.progress.start(10)
        self._set_status("generando cromagrama (DSP)...", ORANGE)
        self.log("Paso 1: Calculando STFT y proyectando cromagrama de 12 notas.")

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
                n_frames = mag.shape[1]
                chroma = np.zeros((12, n_frames), dtype=np.float64)
                octaves = np.full((12, n_frames), 4, dtype=int)
                peak_mag = np.zeros((12, n_frames), dtype=np.float64)

                # Rango musical útil: 55 Hz (La1) a 2000 Hz
                valid_bins = np.where((freqs >= 55.0) & (freqs <= 2000.0))[0]
                for idx in valid_bins:
                    f = freqs[idx]
                    midi = int(round(69 + 12 * np.log2(f / 440.0)))
                    pc = midi % 12
                    octave = midi // 12 - 1
                    row_energy = mag[idx, :] ** 2
                    chroma[pc, :] += row_energy

                    # Conservar la octava dominante por clase de altura en cada trama
                    stronger = mag[idx, :] > peak_mag[pc, :]
                    octaves[pc, stronger] = octave
                    peak_mag[pc, stronger] = mag[idx, stronger]

                # Normalización por frame para atenuar caídas de volumen
                max_per_frame = np.max(chroma, axis=0, keepdims=True)
                chroma_norm = np.where(max_per_frame > 1e-8,
                                       chroma / np.maximum(max_per_frame, 1e-8),
                                       0.0)

                # Guardar imagen limpia del cromagrama para procesamiento OpenCV
                img_path = os.path.join(tempfile.gettempdir(), "cromagrama_opencv.png")
                fig_tmp = Figure(figsize=(8, 3), dpi=120)
                ax_tmp = fig_tmp.add_axes([0, 0, 1, 1])
                ax_tmp.imshow(chroma_norm, aspect="auto", origin="lower", cmap="gray", vmin=0.0, vmax=1.0)
                ax_tmp.axis("off")
                fig_tmp.savefig(img_path, dpi=120)

                self.root.after(0, lambda: self._finish_dsp(chroma_norm, times, octaves, img_path))
            except Exception as exc:
                self.root.after(0, lambda e=str(exc): self._dsp_error(e))

        threading.Thread(target=work, daemon=True).start()

    def _finish_dsp(self, chroma_norm, times, octaves, img_path):
        self.progress.stop()
        self.chroma_matrix = chroma_norm
        self.chroma_times = times
        self.chroma_octaves = octaves
        self.chroma_img_path = img_path

        self.ax_chroma.clear()
        self._style_axes(self.ax_chroma, "Cromagrama (STFT -> 12 clases de altura)", "Tiempo (s)", "Nota")
        duration = len(self.audio) / self.sample_rate
        self.ax_chroma.imshow(
            chroma_norm,
            aspect="auto",
            origin="lower",
            cmap="inferno",
            extent=[0, max(duration, 0.01), -0.5, 11.5]
        )
        self.ax_chroma.set_yticks(range(12))
        self.ax_chroma.set_yticklabels(NOTE_NAMES, fontsize=7)

        self.figure.tight_layout(pad=2.0)
        self.canvas.draw_idle()

        self.dsp_done = True
        self.dsp_button.configure(state="normal")
        self.predict_button.configure(state="normal")
        self._set_status("cromagrama listo · ejecuta detección OpenCV", GREEN)
        self.log("Cromagrama generado y exportado como imagen. Listo para análisis con OpenCV.")

    def _dsp_error(self, error):
        self.progress.stop()
        self.dsp_button.configure(state="normal")
        self._set_status("error durante DSP", RED)
        self.log(f"Error DSP: {error}")
        messagebox.showerror("Error de procesamiento", error)

    # ------------------------------------------------------------------
    # Paso 2: Procesamiento de imagen del cromagrama con OpenCV
    # ------------------------------------------------------------------
    def run_opencv_detection(self):
        if not self.dsp_done or not self.chroma_img_path or not os.path.exists(self.chroma_img_path):
            messagebox.showinfo("Falta cromagrama", "Primero genera el cromagrama en el Paso 1.")
            return
        if cv2 is None:
            messagebox.showerror("Falta OpenCV",
                                 "Instala OpenCV con:\npython -m pip install opencv-python")
            return

        self.predict_button.configure(state="disabled")
        self.progress.start(10)
        self._set_status("analizando cromagrama con OpenCV...", ORANGE)
        self.log("Paso 2: Procesando imagen del cromagrama con OpenCV (umbralizado, morfología y contornos).")

        def work():
            try:
                img = cv2.imread(self.chroma_img_path)
                if img is None:
                    raise ValueError("No se pudo leer la imagen del cromagrama con OpenCV.")

                # 1. Escala de grises y desenfoque gaussiano
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                blurred = cv2.GaussianBlur(gray, (5, 5), 0)

                # 2. Umbralización para aislar picos armónicos dominantes
                _, thresh = cv2.threshold(blurred, 175, 255, cv2.THRESH_BINARY)

                # 3. Operaciones morfológicas:
                #    - Apertura: elimina impulsos de ruido cortos
                #    - Cierre horizontal: une micro-caídas de volumen en una misma nota
                kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1))
                cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_open)
                cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_close)

                # 4. Detección de contornos (regiones tiempo-nota)
                contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                h_img, w_img = cleaned.shape
                duration = len(self.audio) / self.sample_rate
                n_frames = self.chroma_octaves.shape[1]

                detected = []
                for cnt in contours:
                    x, y, w, h = cv2.boundingRect(cnt)
                    if w < 4:  # Descartar artefactos residuales muy estrechos
                        continue

                    # Centro vertical invertido (en OpenCV y=0 está arriba; en imshow origin='lower' y=0 está abajo)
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

                # Ordenar cronológicamente y compactar repeticiones consecutivas inmediatas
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
        self._refresh_table()

        if results:
            first = results[0]
            self.metrics_label.configure(
                text=f"Primera nota: {first['note']}\nFrecuencia: {first['freq']:.2f} Hz"
            )
            self._set_status(f"OpenCV completado · {len(results)} notas detectadas", GREEN)
            self.log(f"OpenCV detectó {len(results)} notas a partir de la imagen del cromagrama.")
            self._render_staff(results)
        else:
            self.metrics_label.configure(text="Frecuencia: -- Hz\nNota: no identificada")
            self._set_status("no se detectaron notas claras en el cromagrama", RED)
            self.log("OpenCV no encontró contornos significativos en el cromagrama.")
            self.ax_staff.clear()
            self._style_staff_axes(self.ax_staff, "Pentagrama (Notación Formal)")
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
        self.log(f"Escala de tabla cambiada a: {SCALE_LABELS[self.current_scale]}")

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
                Paragraph(f"Frecuencia de muestreo: {self.sample_rate} Hz | Escala exportada: {SCALE_LABELS[scale_tag]}",
                          styles["Normal"]),
                Spacer(1, 14),
                Paragraph("Notas detectadas mediante Cromagrama + OpenCV", styles["Heading2"])
            ]

            data = [[SCALE_LABELS[scale_tag], "Nota estimada", "Frecuencia (Hz)"]]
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
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(ORANGE)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]))
            story.extend([
                table,
                Spacer(1, 12),
                Paragraph("Nota: las notas fueron extraídas tras el procesamiento de visión artificial "
                          "(OpenCV) sobre la imagen del cromagrama generado por DSP.",
                          styles["Italic"])
            ])
            doc.build(story)
            self.log(f"Reporte PDF ({SCALE_LABELS[scale_tag]}) guardado en: {path}")
            messagebox.showinfo("Reporte generado", f"Se guardó el reporte en:\n{path}")
        except Exception as exc:
            messagebox.showerror("Error al generar PDF", str(exc))
            self.log(f"Error al generar PDF: {exc}")

    # ------------------------------------------------------------------
    # Renderizado de Pentagrama
    # ------------------------------------------------------------------
    def _render_staff(self, results):
        self.ax_staff.clear()
        self._style_staff_axes(self.ax_staff, "Pentagrama (Notación Formal)")

        if not results:
            self.canvas.draw_idle()
            return

        rendered_music21 = False
        if music21 is not None:
            try:
                s = music21.stream.Stream()
                s.append(music21.clef.TrebleClef())
                s.append(music21.meter.TimeSignature("4/4"))

                for item in results[:12]:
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
                self.log(f"Nota: music21 usará el motor gráfico vectorial interno ({e}).")

        if not rendered_music21:
            self._draw_matplotlib_staff(results)

        self.figure.tight_layout(pad=2.0)
        self.canvas.draw_idle()

    def _draw_matplotlib_staff(self, results):
        ax = self.ax_staff
        ax.clear()
        self._style_staff_axes(ax, "Pentagrama (Notación Formal)")

        ax.set_xlim(0, 10)
        ax.set_ylim(-6, 10)

        staff_lines = [2, 3, 4, 5, 6]
        for y in staff_lines:
            ax.plot([0.5, 9.5], [y, y], color=WHITE, lw=1.2, zorder=1)

        ax.plot([0.5, 0.5], [2, 6], color=WHITE, lw=2, zorder=1)
        ax.plot([9.5, 9.5], [2, 6], color=WHITE, lw=2, zorder=1)
        ax.text(0.7, 3.2, "𝄞", color=ORANGE, fontsize=36, va="center", ha="center", zorder=2)

        if not results:
            return

        max_notes = min(len(results), 12)
        x_positions = np.linspace(2.0, 9.0, max_notes)

        for i, item in enumerate(results[:max_notes]):
            midi = item.get("midi")
            if not midi:
                continue

            steps_from_e4 = (midi - 64) / 2.0
            y_pos = 2.0 + steps_from_e4
            x = x_positions[i]

            if y_pos < 2.0:
                for y_add in np.arange(1.0, y_pos - 0.5, -1.0):
                    ax.plot([x - 0.25, x + 0.25], [y_add, y_add], color="#888888", lw=1.0, zorder=1)
            elif y_pos > 6.0:
                for y_add in np.arange(7.0, y_pos + 0.5, 1.0):
                    ax.plot([x - 0.25, x + 0.25], [y_add, y_add], color="#888888", lw=1.0, zorder=1)

            ax.plot(x, y_pos, "o", color=GREEN, markersize=8, zorder=4)
            stem_dir = 1.8 if y_pos < 4.0 else -1.8
            ax.plot([x + 0.08, x + 0.08], [y_pos, y_pos + stem_dir], color=GREEN, lw=1.5, zorder=3)

            if "♯" in item["note"]:
                ax.text(x - 0.25, y_pos, "♯", color=GREEN, fontsize=11, fontweight="bold",
                        va="center", ha="right", zorder=5)

            label_y = min(-2.5, y_pos - 2.5) if y_pos < 2.0 else -2.5
            ax.text(x, label_y, item["note"], color=WHITE, fontsize=8, fontweight="bold",
                    ha="right", va="top", rotation=35,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor=PANEL, edgecolor="none", alpha=0.8),
                    zorder=6)

    def _prediction_error(self, error):
        self.progress.stop()
        self.predict_button.configure(state="normal")
        self._set_status("error al detectar notas", RED)
        self.log(f"Error de detección: {error}")
        messagebox.showerror("Error de detección", error)


if __name__ == "__main__":
    root = tk.Tk()
    app = MusicNotesApp(root)
    root.mainloop()s