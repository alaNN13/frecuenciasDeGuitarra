# Sistema Inteligente de Detección de Notas Musicales

Aplicación de escritorio desarrollada en **Python (Tkinter)** para el análisis de señales de audio musical mediante procesamiento digital de señales (**DSP**), proyección de **cromagramas**, detección de eventos por **visión artificial (OpenCV)** y transcripción en **notación musical formal**.

## Arquitectura del Flujo de Procesamiento

1. **Adquisición y Reproducción de Audio:**
   - Carga de archivos `.wav` (mono o estéreo con normalización automática a punto flotante) y generador de señal de prueba (`440 Hz` / `La4`).
   - Control de reproducción (`Reproducir / Pausar / Reanudar / Detener`) mediante `sounddevice` con cursor de avance sincronizado en tiempo real.
2. **Análisis Espectral (DSP — STFT):**
   - Cálculo de la Transformada de Fourier de Tiempo Corto (*STFT*) con ventana de Hann (`nperseg = 4096`, solapamiento del 75%).
   - Proyección de energía en el rango útil (`55 Hz` a `2000 Hz`) sobre las **12 clases de altura** (`Do` a `Si`) y estimación de octava dominante por trama.
3. **Detección por Visión Artificial (OpenCV):**
   - Renderizado del cromagrama normalizado y preprocesamiento mediante escala de grises y filtrado gaussiano (`GaussianBlur`).
   - Umbralización binaria y operaciones morfológicas (`MORPH_OPEN` para filtrar ruido impulsivo y `MORPH_CLOSE` horizontal para consolidar notas sostenidas).
   - Extracción de contornos (`findContours`) para determinar tiempo de inicio, nota, octava, número MIDI y frecuencia fundamental ($f = 440 \cdot 2^{(\text{MIDI}-69)/12}$).
4. **Visualización Sincronizada y Notación Formal:**
   - **Forma de onda y Cromagrama:** Barra de desplazamiento horizontal (`ttk.Scrollbar`), selector de ventana temporal (`Todo`, `0.5 s` a `10 s`), zoom con botones o rueda del ratón (`Ctrl + Rueda`) y seguimiento automático durante la reproducción.
   - **Pentagrama en Clave de Sol:** Mapeo diatónico exacto con líneas adicionales dinámicas, orientación automática de plicas, barras de compás cada 4 notas, paginación navegable y resaltado sincronizado al seleccionar filas en la tabla.
   - **Paletas Cálidas Configurables:** Selector dinámico de temas (*Ámbar & Brasa*, *Terracota & Sol*, *Oro & Grafito Cálido* y *Carmesí & Marfil*).
5. **Tabla Interactiva y Reportes PDF:**
   - Conversión dinámica de marcas temporales (`ms - puntual`, `ms`, `s`, `ns`) desde la cabecera `Tiempo ⇅`.
   - Exportación de reportes estructurados en formato **PDF** (`reportlab`) en la escala temporal elegida.

## Requisitos e Instalación

```bash
python -m pip install numpy scipy matplotlib sounddevice reportlab music21 opencv-python
