"""
Live transcription of system audio with faster-whisper.

python live_transcriber.py [--diagnose]
pip install faster-whisper pyaudiowpatch numpy
"""

import datetime as dt
import logging
import os
import queue
import subprocess
import sys
import threading
import time
import traceback

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np

WHISPER_RATE = 16000
BLOCK_SEC = 0.2
MIN_CHUNK_SEC = 3.0
MAX_CHUNK_SEC = 12.0
SILENCE_TAIL_SEC = 0.6
SILENCE_RMS = 0.003
PAUSE_RATIO = 0.12  # relative to the chunk's 75th-percentile level
PARTIAL_SEC = 0.8
CUT_SEARCH_SEC = 3.0  # at MAX_CHUNK_SEC, cut at the quietest block within this window

MODELS = ["tiny", "base", "small", "medium", "large-v3-turbo", "large-v3"]
LOOPBACK_SUFFIX = " [Loopback]"


def documents_dir():
    if sys.platform.startswith("win"):
        try:
            import ctypes
            buf = ctypes.create_unicode_buffer(260)
            # CSIDL_PERSONAL: follows the folder if OneDrive has relocated it.
            if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0 and buf.value:
                return buf.value
        except Exception:
            pass
    return os.path.join(os.path.expanduser("~"), "Documents")


TRANSCRIPT_DIR = os.path.join(documents_dir(), "Transcripts")
LOG_PATH = os.path.join(TRANSCRIPT_DIR, "live_transcriber.log")
log = logging.getLogger("live_transcriber")


def package_versions():
    from importlib import metadata
    out = {}
    for pkg in ["faster-whisper", "ctranslate2", "pyaudiowpatch", "numpy", "onnxruntime",
                "av", "huggingface-hub", "nvidia-cublas-cu12", "nvidia-cudnn-cu12"]:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def setup_logging():
    os.makedirs(TRANSCRIPT_DIR, exist_ok=True)
    logging.basicConfig(filename=LOG_PATH, level=logging.INFO, encoding="utf-8",
                        format="%(asctime)s %(levelname)s [%(threadName)s] %(message)s",
                        force=True)
    log.info("==== Live Transcriber started ====")
    log.info("Python %s on %s", sys.version.split()[0], sys.platform)
    log.info("Packages: %s", package_versions())

    def thread_hook(args):
        log.error("Uncaught error in thread %s:\n%s", args.thread.name,
                  "".join(traceback.format_exception(args.exc_type, args.exc_value,
                                                     args.exc_traceback)))
    threading.excepthook = thread_hook


def quiet_hf_hub():
    try:
        from huggingface_hub.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
    except Exception:
        pass


_dll_dirs = None


def add_nvidia_dll_dirs():
    # pip's nvidia-cublas-cu12 / nvidia-cudnn-cu12 put their DLLs in site-packages/nvidia/*/bin,
    # which Windows doesn't search on its own.
    global _dll_dirs
    if _dll_dirs is None:
        _dll_dirs = _register_nvidia_dll_dirs()
    return _dll_dirs


def _register_nvidia_dll_dirs():
    if not sys.platform.startswith("win"):
        return []
    import glob
    import importlib.util
    try:
        spec = importlib.util.find_spec("nvidia")
    except (ImportError, ValueError):
        spec = None
    if spec is None or not spec.submodule_search_locations:
        return []
    found = []
    for root in spec.submodule_search_locations:
        for d in glob.glob(os.path.join(root, "*", "bin")):
            if d not in found:
                found.append(d)
    for d in found:
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
        try:
            os.add_dll_directory(d)
        except (OSError, AttributeError):
            pass
    return found


def language_error(language):
    if language is None:
        return None
    from faster_whisper.tokenizer import _LANGUAGE_CODES
    if language in _LANGUAGE_CODES:
        return None
    return (f"'{language}' is not a language code Whisper knows. Use a code such as "
            "en, es, de, fr or ja, or leave Language blank to detect it automatically.")


GPU_HELP = ("GPU mode could not start. Close the app and run 'Start Live Transcriber.bat' "
            "again so it can install the NVIDIA libraries, and make sure your NVIDIA driver "
            "is up to date. You can untick NVIDIA GPU to keep using the CPU meanwhile.")


def load_model(model_name, use_gpu):
    if use_gpu:
        add_nvidia_dll_dirs()
    quiet_hf_hub()
    from faster_whisper import WhisperModel
    if use_gpu:
        return WhisperModel(model_name, device="cuda", compute_type="float16")
    return WhisperModel(model_name, device="cpu", compute_type="int8")


def transcribe(model, audio, language, prompt=None, beam_size=5):
    segments, _ = model.transcribe(audio, language=language, beam_size=beam_size, vad_filter=True,
                                   condition_on_previous_text=False, initial_prompt=prompt)
    return " ".join(s.text.strip() for s in segments).strip()


def to_16k(x, rate):
    x =np.asarray(x, dtype=np.float32)
    if rate == WHISPER_RATE or len(x) == 0:
        return x
    factor = rate / WHISPER_RATE
    if float(factor).is_integer():
        f = int(factor)
        n = len(x) // f * f
        return x[:n].reshape(-1, f).mean(axis=1).astype(np.float32)
    width = max(1, round(factor))
    if width > 1:
        x = np.convolve(x, np.ones(width, dtype=np.float32) / width, mode="same")
    n = int(len(x) / factor)
    return np.interp(np.arange(n) * factor, np.arange(len(x)), x).astype(np.float32)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def list_loopback_devices(p):
    devices = []
    for info in p.get_loopback_device_info_generator():
        devices.append((info["name"].replace(LOOPBACK_SUFFIX, ""), info))
    try:
        default = p.get_default_wasapi_loopback()["name"].replace(LOOPBACK_SUFFIX, "")
    except Exception as e:
        log.warning("No default loopback device: %s", e)
        default = None
    return devices, default


def find_loopback(p, name):
    if name is None:
        return p.get_default_wasapi_loopback()
    for shown, info in list_loopback_devices(p)[0]:
        if shown == name:
            return info
    raise LookupError(f"'{name}' is no longer available. Press Refresh and pick again.")


class LoopbackStream:
    # WASAPI loopback delivers no data at all while the device is silent,
    # so read_block pads gaps with zeros.

    def __init__(self, pyaudio, p, info):
        self.rate = int(info["defaultSampleRate"])
        self.channels = max(1, int(info["maxInputChannels"]))
        self.block = round(self.rate * BLOCK_SEC)
        self.q = queue.Queue()
        self.pending = np.zeros(0, dtype=np.float32)
        self._continue = pyaudio.paContinue
        self.stream = p.open(format=pyaudio.paFloat32, channels=self.channels, rate=self.rate,
                             input=True, input_device_index=info["index"],
                             frames_per_buffer=int(self.rate * 0.05),
                             stream_callback=self._callback)

    def _callback(self, in_data, frame_count, time_info, status):
        self.q.put(in_data)
        return (in_data, self._continue)

    def read_block(self):
        deadline = time.monotonic() + BLOCK_SEC * 2
        while len(self.pending) < self.block:
            try:
                data = self.q.get(timeout=max(0.01, deadline - time.monotonic()))
            except queue.Empty:
                missing = self.block - len(self.pending)
                self.pending = np.concatenate([self.pending, np.zeros(missing, np.float32)])
                break
            frames = np.frombuffer(data, dtype=np.float32).reshape(-1, self.channels).mean(axis=1)
            self.pending = np.concatenate([self.pending, frames])
        out, self.pending = self.pending[:self.block], self.pending[self.block:]
        return out

    def close(self):
        try:
            self.stream.stop_stream()
            self.stream.close()
        except Exception as e:
            log.warning("Closing stream: %s", e)


def capture_loop(pyaudio, device_name, stop_event, chunk_q, session_start, ui_q):
    try:
        with pyaudio.PyAudio() as p:
            info = find_loopback(p, device_name)
            shown = info["name"].replace(LOOPBACK_SUFFIX, "")
            stream = LoopbackStream(pyaudio, p, info)
            log.info("Capturing '%s' at %d Hz, %d channels", shown, stream.rate, stream.channels)
            ui_q.put(("status", f"Listening to: {shown}. If the Level bar stays empty while "
                                "sound plays, Stop and pick another device in 'Listen to'."))
            try:
                _segment(stream, stop_event, chunk_q, session_start, ui_q)
            finally:
                stream.close()
    except Exception as e:
        log.error("Capture failed:\n%s", traceback.format_exc())
        ui_q.put(("error", f"Could not record from that device: {type(e).__name__}: {e}"))
    finally:
        chunk_q.put(None)


def _segment(stream, stop_event, chunk_q, session_start, ui_q):
    tail_blocks = max(1, round(SILENCE_TAIL_SEC / BLOCK_SEC))
    partial_blocks = max(1, round(PARTIAL_SEC / BLOCK_SEC))
    search_blocks = max(1, round(CUT_SEARCH_SEC / BLOCK_SEC))
    buf, levels = [], []
    chunk_t0 = None
    since_partial = 0
    peak_since_log, last_log = 0.0, time.monotonic()

    def flush(n=None):
        nonlocal buf, levels, chunk_t0, since_partial
        n = len(buf) if n is None else n
        if n:
            audio = np.concatenate(buf[:n])
            if rms(audio) >= SILENCE_RMS:
                chunk_q.put(("final", chunk_t0, to_16k(audio, stream.rate)))
                ui_q.put(("chunk", None))
                log.info("Chunk sent: %.1f s, level %.3f", len(audio) / stream.rate, rms(audio))
        buf, levels = buf[n:], levels[n:]
        chunk_t0 = chunk_t0 + n * BLOCK_SEC if buf else None
        since_partial = 0

    try:
        while not stop_event.is_set():
            block = stream.read_block()
            level = rms(block)
            ui_q.put(("level", level))
            peak_since_log = max(peak_since_log, level)
            if time.monotonic() - last_log >= 10:
                log.info("Loudest level in the last 10 s: %.4f", peak_since_log)
                peak_since_log, last_log = 0.0, time.monotonic()

            if chunk_t0 is None:
                chunk_t0 = time.time() - session_start
            buf.append(block)
            levels.append(level)

            secs = len(buf) * BLOCK_SEC
            # Relative threshold so background noise under speech still allows a cut.
            quiet_level = max(SILENCE_RMS, PAUSE_RATIO * float(np.percentile(levels, 75)))
            quiet_tail = all(l < quiet_level for l in levels[-tail_blocks:])
            if secs >= MAX_CHUNK_SEC:
                window = levels[-search_blocks:]
                flush(len(levels) - len(window) + int(np.argmin(window)) + 1)
            elif secs >= MIN_CHUNK_SEC and quiet_tail:
                flush()
            elif secs >= SILENCE_TAIL_SEC * 2 and all(l < SILENCE_RMS for l in levels):
                buf, levels, chunk_t0 = [], [], None
            else:
                since_partial += 1
                if since_partial >= partial_blocks and chunk_q.empty():
                    since_partial = 0
                    audio = np.concatenate(buf)
                    if rms(audio) >= SILENCE_RMS:
                        chunk_q.put(("partial", chunk_t0, to_16k(audio, stream.rate)))
    finally:
        flush()


class AudioThread(threading.Thread):
    def __init__(self, ui_q):
        super().__init__(daemon=True, name="audio")
        self.ui_q = ui_q
        self.jobs = queue.Queue()

    def run(self):
        try:
            import pyaudiowpatch as pyaudio
        except Exception as e:
            log.error("Importing pyaudiowpatch failed:\n%s", traceback.format_exc())
            self.ui_q.put(("error", "The audio library (pyaudiowpatch) is missing or broken. "
                                    "Run 'Start Live Transcriber.bat' to install it.\n\n"
                                    f"Details: {e}"))
            return
        while True:
            job = self.jobs.get()
            if job[0] == "list":
                try:
                    with pyaudio.PyAudio() as p:
                        devices, default = list_loopback_devices(p)
                    names = [name for name, _ in devices]
                    log.info("Devices: %s (default: %s)", names, default)
                    self.ui_q.put(("devices", (names, default)))
                except Exception as e:
                    log.error("Listing devices failed:\n%s", traceback.format_exc())
                    self.ui_q.put(("error", f"Could not list audio devices: {e}"))
            elif job[0] == "capture":
                capture_loop(pyaudio, *job[1:])


def transcribe_loop(model, chunk_q, stop_event, language, ui_q):
    try:
        _transcribe_chunks(model, chunk_q, stop_event, language, ui_q)
    except Exception as e:
        log.error("Transcription failed:\n%s", traceback.format_exc())
        ui_q.put(("error", f"Transcription failed: {type(e).__name__}: {e}"))
    finally:
        stop_event.set()  # capture must not outlive the transcriber
        ui_q.put(("stopped", None))


def _transcribe_chunks(model, chunk_q, stop_event, language, ui_q):
    prompt = None
    stop_seen_at = None
    while True:
        try:
            item = chunk_q.get(timeout=0.5)
        except queue.Empty:
            if stop_event.is_set():
                stop_seen_at = stop_seen_at or time.time()
                if time.time() - stop_seen_at > 5:
                    log.warning("Capture did not finish within 5 s of Stop")
                    return
            continue
        if item is None:
            return

        kind, t0, audio = item
        if kind == "partial":
            if stop_event.is_set() or not chunk_q.empty():
                continue  # stale: newer audio is already waiting
            ui_q.put(("partial", (t0, transcribe(model, audio, language, prompt, beam_size=1))))
            continue

        started = time.monotonic()
        text = transcribe(model, audio, language, prompt)
        took = time.monotonic() - started
        log.info("Transcribed %.1f s of audio in %.1f s: %d characters",
                 len(audio) / WHISPER_RATE, took, len(text))
        ui_q.put(("transcribed", text))
        if text:
            ui_q.put(("text", (t0, text)))
            prompt = text[-200:]
        backlog = chunk_q.qsize()
        if backlog >= 3:
            ui_q.put(("status", f"Running behind by {backlog} chunks. "
                                "A smaller model will keep up better."))


def run_app():
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext, ttk

    class App:
        def __init__(self, root):
            self.root = root
            root.title("Live Transcriber")
            root.geometry("760x480")
            root.minsize(520, 300)
            root.report_callback_exception = self.on_tk_error

            self.ui_q = queue.Queue()
            self.stop_event = None
            self.running = False
            self.out_file = None
            self.lines = []
            self.session_started = None
            self.model = None
            self.model_key = None
            self.counts = {"chunks": 0, "done": 0, "empty": 0}

            bar = ttk.Frame(root, padding=(8, 8, 8, 4))
            bar.pack(fill="x")
            ttk.Label(bar, text="Model").pack(side="left")
            self.model_var = tk.StringVar(value="small")
            self.model_box = ttk.Combobox(bar, textvariable=self.model_var, values=MODELS,
                                          width=13, state="readonly")
            self.model_box.pack(side="left", padx=(4, 10))
            ttk.Label(bar, text="Language").pack(side="left")
            self.lang_var = tk.StringVar(value="en")
            self.lang_entry = ttk.Entry(bar, textvariable=self.lang_var, width=5)
            self.lang_entry.pack(side="left", padx=(4, 10))
            self.gpu_var = tk.BooleanVar(value=False)
            self.gpu_check = ttk.Checkbutton(bar, text="NVIDIA GPU", variable=self.gpu_var)
            self.gpu_check.pack(side="left", padx=(0, 10))
            self.top_var = tk.BooleanVar(value=False)
            ttk.Checkbutton(bar, text="Always on top", variable=self.top_var,
                            command=lambda: root.attributes("-topmost", self.top_var.get())
                            ).pack(side="left")
            self.start_btn = ttk.Button(bar, text="Start", command=self.toggle)
            self.start_btn.pack(side="right")
            ttk.Button(bar, text="Export...", command=self.export).pack(side="right", padx=(6, 0))
            ttk.Button(bar, text="Open folder", command=self.open_folder).pack(side="right", padx=(6, 0))

            bar2 = ttk.Frame(root, padding=(8, 0, 8, 6))
            bar2.pack(fill="x")
            ttk.Label(bar2, text="Listen to").pack(side="left")
            self.default_label = "Windows default"
            self.device_var = tk.StringVar(value="Loading devices...")
            self.device_names = []
            self.device_box = ttk.Combobox(bar2, textvariable=self.device_var, width=50,
                                           state="readonly")
            self.device_box.pack(side="left", padx=(4, 6))
            self.refresh_btn = ttk.Button(bar2, text="Refresh", command=self.refresh_devices)
            self.refresh_btn.pack(side="left")
            self.meter = ttk.Progressbar(bar2, length=140, maximum=100, mode="determinate")
            self.meter.pack(side="right")
            ttk.Label(bar2, text="Level").pack(side="right", padx=(0, 6))

            self.text = scrolledtext.ScrolledText(root, wrap="word", font=("Segoe UI", 11),
                                                  padx=8, pady=6)
            self.text.pack(fill="both", expand=True, padx=8)
            self.text.configure(state="disabled")
            self.text.tag_configure("time", foreground="#888888")
            self.text.tag_configure("partial", foreground="#888888",
                                    font=("Segoe UI", 11, "italic"))

            bottom = ttk.Frame(root, padding=(8, 4))
            bottom.pack(fill="x")
            self.status = tk.StringVar(value="Press Start, then play something with speech.")
            ttk.Label(bottom, textvariable=self.status, wraplength=520).pack(side="left")
            self.counter = tk.StringVar(value="")
            ttk.Label(bottom, textvariable=self.counter, foreground="#666666").pack(side="right")

            root.protocol("WM_DELETE_WINDOW", self.on_close)
            self.audio = AudioThread(self.ui_q)
            self.audio.start()
            self.refresh_devices()
            root.after(100, self.poll)

        def toggle(self):
            self.stop() if self.running else self.start()

        def set_controls(self, enabled):
            state = "normal" if enabled else "disabled"
            self.model_box.configure(state="readonly" if enabled else "disabled")
            self.device_box.configure(state="readonly" if enabled else "disabled")
            for w in (self.lang_entry, self.gpu_check, self.refresh_btn):
                w.configure(state=state)

        def refresh_devices(self):
            self.audio.jobs.put(("list",))

        def show_devices(self, names, default_name):
            label = f"Windows default (now: {default_name})" if default_name else "Windows default"
            previous = self.device_var.get()
            self.default_label = label
            self.device_names = names
            self.device_box.configure(values=[label] + names)
            self.device_var.set(previous if previous in names else label)

        def update_counter(self):
            c = self.counts
            self.counter.set(f"Audio chunks {c['chunks']}  |  transcribed {c['done']}"
                             f"  |  no speech found {c['empty']}")

        def start(self):
            os.makedirs(TRANSCRIPT_DIR, exist_ok=True)
            self.session_started = dt.datetime.now()
            name = self.session_started.strftime("transcript_%Y-%m-%d_%H-%M-%S.txt")
            self.out_file = os.path.join(TRANSCRIPT_DIR, name)
            self.lines = []
            self.counts = {"chunks": 0, "done": 0, "empty": 0}
            self.update_counter()
            self.text.configure(state="normal")
            self.text.delete("1.0", "end")
            self.text.configure(state="disabled")
            self.running = True
            self.set_controls(False)
            self.start_btn.configure(text="Stop", state="disabled")
            self.status.set("Loading model. The first time, it downloads, which can take a few minutes.")
            chosen = self.device_var.get()
            device = chosen if chosen in self.device_names else None
            language = self.lang_var.get().strip().lower()
            settings = (self.model_var.get(), self.gpu_var.get(),
                        None if language in ("", "auto") else language, device)
            log.info("Start: model=%s gpu=%s language=%s device=%s", *settings)
            threading.Thread(target=self.load_and_run, args=settings, daemon=True,
                             name="model").start()

        def load_and_run(self, model_name, use_gpu, language, device):
            key = (model_name, use_gpu)
            error = language_error(language)
            if error:
                self.ui_q.put(("error", error))
                self.ui_q.put(("stopped", None))
                return
            try:
                if self.model is None or self.model_key != key:
                    self.model, self.model_key = None, None
                    t = time.monotonic()
                    model = load_model(model_name, use_gpu)
                    log.info("Model loaded in %.1f s", time.monotonic() - t)
                    self.ui_q.put(("status", "Model loaded. Running a quick test..."))
                    transcribe(model, np.zeros(WHISPER_RATE, dtype=np.float32), language or "en")
                    log.info("Model test passed")
                    self.model, self.model_key = model, key
            except Exception as e:
                log.error("Model load/test failed:\n%s", traceback.format_exc())
                detail = f"{type(e).__name__}: {e}"
                msg = f"{GPU_HELP}\n\nDetails: {detail}" if use_gpu else f"Could not load model: {detail}"
                self.ui_q.put(("error", msg))
                self.ui_q.put(("stopped", None))
                return

            self.stop_event = threading.Event()
            chunk_q = queue.Queue()
            self.ui_q.put(("started", None))
            self.audio.jobs.put(("capture", device, self.stop_event, chunk_q, time.time(), self.ui_q))
            threading.Thread(target=transcribe_loop, daemon=True, name="transcribe",
                             args=(self.model, chunk_q, self.stop_event, language, self.ui_q)).start()

        def stop(self):
            if self.stop_event:
                self.stop_event.set()
            self.start_btn.configure(state="disabled")
            self.status.set("Finishing the last bit of audio...")

        def export(self):
            if not self.lines:
                messagebox.showinfo("Live Transcriber", "Nothing to export yet.")
                return
            started = self.session_started or dt.datetime.now()
            path = filedialog.asksaveasfilename(
                title="Export transcript", initialdir=TRANSCRIPT_DIR,
                initialfile=started.strftime("transcript_%Y-%m-%d_%H-%M"),
                defaultextension=".txt",
                filetypes=[("Text file", "*.txt"), ("Markdown file", "*.md")])
            if not path:
                return
            if path.lower().endswith(".md"):
                body = [f"# Transcript {started:%Y-%m-%d %H:%M}", ""]
                for stamp, text in self.lines:
                    body += [f"**[{stamp}]** {text}", ""]
            else:
                body = [f"[{stamp}] {text}" for stamp, text in self.lines]
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write("\n".join(body).rstrip() + "\n")
            except OSError as e:
                messagebox.showerror("Live Transcriber", f"Could not save: {e}")
                return
            self.status.set(f"Exported to {path}")

        def open_folder(self):
            os.makedirs(TRANSCRIPT_DIR, exist_ok=True)
            if sys.platform.startswith("win"):
                os.startfile(TRANSCRIPT_DIR)
            else:
                subprocess.Popen(["xdg-open", TRANSCRIPT_DIR])

        def on_close(self):
            if self.stop_event:
                self.stop_event.set()
            log.info("Window closed")
            self.root.destroy()

        def on_tk_error(self, exc, val, tb):
            log.error("Window error:\n%s", "".join(traceback.format_exception(exc, val, tb)))
            self.status.set(f"Error: {val} (details in the log file)")

        def clear_partial(self):
            ranges = self.text.tag_ranges("partial")
            if ranges:
                self.text.delete(ranges[0], ranges[-1])

        def show_partial(self, t0, text):
            self.text.configure(state="normal")
            self.clear_partial()
            if text:
                stamp = time.strftime("%H:%M:%S", time.gmtime(t0))
                self.text.insert("end", f"[{stamp}] {text}\n", "partial")
                self.text.see("end")
            self.text.configure(state="disabled")

        def add_line(self, t0, text):
            stamp = time.strftime("%H:%M:%S", time.gmtime(t0))
            self.text.configure(state="normal")
            self.clear_partial()
            self.text.insert("end", f"[{stamp}] ", "time")
            self.text.insert("end", text + "\n")
            self.text.see("end")
            self.text.configure(state="disabled")
            self.lines.append((stamp, text))
            try:
                with open(self.out_file, "a", encoding="utf-8") as f:
                    f.write(f"[{stamp}] {text}\n")
            except OSError as e:
                log.error("Autosave failed: %s", e)
                self.status.set(f"Autosave failed: {e}. Use Export to save.")

        def handle(self, kind, payload):
            if kind == "level":
                self.meter["value"] = min(100.0, (payload / 0.3) ** 0.5 * 100)
            elif kind == "chunk":
                self.counts["chunks"] += 1
                self.update_counter()
            elif kind == "transcribed":
                self.counts["done" if payload else "empty"] += 1
                self.update_counter()
                if not payload:
                    self.show_partial(0, "")
            elif kind == "text":
                self.add_line(*payload)
            elif kind == "partial":
                if self.running:
                    self.show_partial(*payload)
            elif kind == "devices":
                self.show_devices(*payload)
            elif kind == "status":
                self.status.set(payload)
            elif kind == "started":
                self.start_btn.configure(text="Stop", state="normal")
                self.status.set("Listening. Play a video or anything with speech.")
            elif kind == "error":
                self.status.set(payload.splitlines()[0])
                messagebox.showerror("Live Transcriber", f"{payload}\n\nLog file: {LOG_PATH}")
            elif kind == "stopped":
                self.running = False
                self.show_partial(0, "")
                self.meter["value"] = 0
                self.set_controls(True)
                self.start_btn.configure(text="Start", state="normal")
                if self.out_file and os.path.exists(self.out_file):
                    self.status.set(f"Stopped. Saved to {self.out_file}")
                else:
                    self.status.set("Stopped. No speech was picked up.")
                log.info("Session stopped: %s", self.counts)

        def poll(self):
            try:
                while True:
                    kind, payload = self.ui_q.get_nowait()
                    try:
                        self.handle(kind, payload)
                    except Exception:
                        log.error("Handling '%s' failed:\n%s", kind, traceback.format_exc())
            except queue.Empty:
                pass
            finally:
                self.root.after(100, self.poll)

    root = tk.Tk()
    try:
        ttk.Style().theme_use("vista" if sys.platform.startswith("win") else "clam")
    except tk.TclError:
        pass
    App(root)
    root.mainloop()


def run_diagnostics():
    report_path = os.path.join(TRANSCRIPT_DIR, "diagnostics.txt")
    lines = []

    def say(msg=""):
        print(msg, flush=True)
        lines.append(msg)

    say("LIVE TRANSCRIBER DIAGNOSTICS")
    say(f"Time: {dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    say(f"Python: {sys.version.split()[0]} ({sys.executable})")
    say(f"Transcripts folder: {TRANSCRIPT_DIR}")
    for pkg, ver in package_versions().items():
        say(f"  {pkg}: {ver}")

    say("\n[1] Audio devices")
    try:
        import pyaudiowpatch as pyaudio
    except Exception as e:
        say(f"  FAIL: cannot import pyaudiowpatch: {type(e).__name__}: {e}")
        return _finish(say, lines, report_path)
    try:
        with pyaudio.PyAudio() as p:
            devices, default = list_loopback_devices(p)
    except Exception as e:
        say(f"  FAIL: cannot list devices: {type(e).__name__}: {e}")
        return _finish(say, lines, report_path)
    say(f"  Windows default output: {default}")
    for name, info in devices:
        say(f"  - {name}  ({int(info['defaultSampleRate'])} Hz, {info['maxInputChannels']} ch)")
    if not devices:
        say("  FAIL: Windows reports no output devices that can be recorded.")
        return _finish(say, lines, report_path)

    say("\n[2] Which device hears your audio")
    input("  Start playing a video WITH SPEECH, keep it playing, then press Enter here... ")
    results = []
    for name, _ in devices:
        try:
            with pyaudio.PyAudio() as p:
                stream = LoopbackStream(pyaudio, p, find_loopback(p, name))
                try:
                    audio = np.concatenate([stream.read_block() for _ in range(int(3 / BLOCK_SEC))])
                finally:
                    stream.close()
            level = rms(audio)
            verdict = "HEARS AUDIO" if level >= SILENCE_RMS else "silent"
            say(f"  {verdict:12} level {level:.4f}  {name}")
            results.append((level, name))
        except Exception as e:
            say(f"  ERROR        {name}: {type(e).__name__}: {e}")
    hearing = [r for r in results if r[0] >= SILENCE_RMS]
    if not hearing:
        say("  FAIL: no device picked up any sound. Check that the video is playing and not muted,")
        say("  and look at Settings > System > Sound > Volume mixer for your browser's output device.")
        return _finish(say, lines, report_path)
    best = max(hearing, key=lambda r: r[0])
    say(f"  Best device: {best[1]}")

    say("\n[3] Speech recognition on the CPU (model 'small')")
    try:
        t = time.monotonic()
        model = load_model("small", use_gpu=False)
        say(f"  Model loaded in {time.monotonic() - t:.1f} s")
        say("  Recording 8 seconds from the best device. Keep the video playing...")
        with pyaudio.PyAudio() as p:
            stream = LoopbackStream(pyaudio, p, find_loopback(p, best[1]))
            try:
                audio = np.concatenate([stream.read_block() for _ in range(int(8 / BLOCK_SEC))])
            finally:
                stream.close()
        say(f"  Recorded level: {rms(audio):.4f}")
        t = time.monotonic()
        text = transcribe(model, to_16k(audio, stream.rate), "en")
        say(f"  Transcribed in {time.monotonic() - t:.1f} s")
        say(f"  RESULT: {text!r}" if text else "  RESULT: no speech recognized in that clip")
    except Exception as e:
        say(f"  FAIL: {type(e).__name__}: {e}")
        say("  " + traceback.format_exc().replace("\n", "\n  "))

    say("\n[4] NVIDIA GPU")
    try:
        add_nvidia_dll_dirs()
        import ctranslate2
        n = ctranslate2.get_cuda_device_count()
        say(f"  CUDA devices seen: {n}")
        if n:
            model = load_model("tiny", use_gpu=True)
            transcribe(model, np.zeros(WHISPER_RATE, dtype=np.float32), "en")
            say("  PASS: GPU mode works")
    except Exception as e:
        say(f"  FAIL: {type(e).__name__}: {e}")
    return _finish(say, lines, report_path)


def _finish(say, lines, report_path):
    say(f"\nLog file: {LOG_PATH}")
    try:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"Report saved to: {report_path}")
    except OSError as e:
        print(f"Could not save report: {e}")


if __name__ == "__main__":
    setup_logging()
    if "--diagnose" in sys.argv:
        run_diagnostics()
    else:
        run_app()
