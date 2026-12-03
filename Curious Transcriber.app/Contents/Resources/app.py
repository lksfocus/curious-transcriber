# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "parakeet-mlx==0.8.0",
#   "mlx==0.32.5",
#   "python-docx==1.2.0",
#   "imageio-ffmpeg==0.8.2",
#   "reportlab==5.1.3",
# ]
# ///
# Exact pins (plus app.py.lock for everything underneath) so a new release upstream can't
# break the app on a later launch. MLX needs macOS 14 or newer.
"""
Curious Transcriber: local, private transcription for Apple Silicon Macs.
Speech recognition by NVIDIA Parakeet (TDT 0.6B v3) running on MLX.

Runs a small web page on this Mac only (127.0.0.1). Audio never leaves the machine.
Start it with Curious Transcriber.app, or:  uv run app.py
"""

from __future__ import annotations

import atexit
import json
import mimetypes
import os
import platform
import queue
import random
import re
import shutil
import signal
import string
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

APP_VERSION = "1.2"   # the launcher compares this with the running server's version
APP_DIR = Path(__file__).resolve().parent
OUT_ROOT = Path(os.environ.get("TRANSCRIBER_OUTPUT", Path.home() / "Documents" / "Transcripts"))
MODEL_ID = os.environ.get("TRANSCRIBER_MODEL", "mlx-community/parakeet-tdt-0.6b-v3")
SUPPORT_DIR = Path(os.environ.get("TRANSCRIBER_SUPPORT",
                   Path.home() / "Library" / "Application Support" / "Curious Transcriber"))
PORT_FILE = SUPPORT_DIR / "port"
INCOMING_DIR = SUPPORT_DIR / "incoming"          # copies of drag-and-dropped files
LEGACY_INCOMING_DIR = OUT_ROOT / ".incoming"     # where versions before 1.2 kept them   # the launcher reads this to find the running server
FAKE = os.environ.get("TRANSCRIBER_FAKE") == "1"
# Stop when no page has polled for this long and nothing is being transcribed, so the model
# doesn't sit in memory for ever after the window is closed.
IDLE_EXIT_SECONDS = float(os.environ.get("TRANSCRIBER_IDLE_EXIT") or 600)  # test mode without the model
IS_MAC = sys.platform == "darwin"

# Files a browser can play directly in the review pane (otherwise we make an audio proxy).
PLAYABLE = {".mp4", ".m4v", ".mov", ".m4a", ".mp3", ".wav", ".aac", ".webm"}
MEDIA_EXT = PLAYABLE | {".mxf", ".mkv", ".avi", ".flac", ".ogg", ".opus", ".aif", ".aiff",
                        ".wma", ".mts", ".m2ts", ".3gp", ".caf", ".mpg", ".mpeg"}

LOW_CONFIDENCE = 0.6   # words below this are underlined for review
PARA_GAP = 2.0         # seconds of silence that starts a new paragraph
PARA_MAX_SECONDS = 60
PARA_MAX_WORDS = 140


# --------------------------------------------------------------------------- ffmpeg

def setup_ffmpeg() -> str:
    """Use the system ffmpeg if there is one, otherwise the bundled one from imageio-ffmpeg."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    bindir = SUPPORT_DIR / "bin"   # app bundle may be read-only, so not next to app.py
    bindir.mkdir(parents=True, exist_ok=True)
    link = bindir / "ffmpeg"
    if not link.exists():
        try:
            link.symlink_to(exe)
        except OSError:
            shutil.copy2(exe, link)
    os.environ["PATH"] = f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}"
    return str(link)


FFMPEG = "ffmpeg"


def media_duration(path: Path) -> float:
    """Duration in seconds, read from ffmpeg's banner (ffprobe is not always available)."""
    p = subprocess.run([FFMPEG, "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", p.stderr)
    if not m:
        return 0.0
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


class UserError(Exception):
    """A problem explained in one plain sentence for the user (details go to the log)."""


MSG_MISSING = ("The original file couldn't be found. If it's on an external drive, reconnect it, "
               "then click Try again.")
MSG_PERMISSION = ("macOS didn't let Curious Transcriber read this file. Check System Settings → "
                  "Privacy & Security → Files and Folders, then click Try again.")
MSG_DISK = "Your Mac is out of disk space. Free up some space, then click Try again."
MSG_NOT_MEDIA = "This doesn't look like an audio or video file Curious Transcriber can read."
MSG_NO_AUDIO = "This file has no audio track, so there's nothing to transcribe."
MSG_GENERIC = ("Something went wrong transcribing this file. Click Try again. If it keeps happening, "
               "the details are in ~/Library/Logs/Curious Transcriber.log.")


def friendly_error(e: BaseException) -> str:
    """One plain sentence for the user. The full exception is printed to the log separately."""
    if isinstance(e, UserError):
        return str(e)
    if isinstance(e, OSError):
        if e.errno == 28:
            return MSG_DISK
        if isinstance(e, PermissionError):
            return MSG_PERMISSION
        if isinstance(e, FileNotFoundError):
            return MSG_MISSING
    text = str(e)
    if "No space left on device" in text:
        return MSG_DISK
    if "Operation not permitted" in text or "Permission denied" in text:
        return MSG_PERMISSION
    if "No such file or directory" in text:
        return MSG_MISSING
    if "Invalid data found when processing input" in text or "does not contain any stream" in text:
        return MSG_NOT_MEDIA
    return MSG_GENERIC


def run_ffmpeg(args: list[str]) -> None:
    p = subprocess.run([FFMPEG, "-nostdin", "-y", "-loglevel", "error", *args],
                       capture_output=True, text=True, errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({p.returncode}): {p.stderr.strip()[-2000:]}")


def probe(path: Path) -> dict:
    """Duration and streams, read from ffmpeg's banner. Raises UserError for files we can't use."""
    if not path.exists():
        raise UserError(MSG_MISSING)
    try:
        with open(path, "rb") as f:
            f.read(1)
    except OSError as e:
        raise UserError(friendly_error(e)) from e
    p = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-i", str(path)],
                       capture_output=True, text=True, errors="replace")
    streams = re.findall(r"Stream #\d+:\d+[^:\n]*: (Audio|Video): ([^\n]*)", p.stderr)
    if not streams:
        print(f"ffmpeg can't read {path}:\n{p.stderr[-2000:]}")
        raise UserError(friendly_error(RuntimeError(p.stderr)) if "Permission" in p.stderr
                        or "not permitted" in p.stderr else MSG_NOT_MEDIA)
    audio = sum(1 for kind, _ in streams if kind == "Audio")
    if audio == 0:
        raise UserError(MSG_NO_AUDIO)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", p.stderr)
    duration = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0
    video = any(kind == "Video" and "attached pic" not in rest for kind, rest in streams)
    return {"duration": duration, "audio_streams": audio, "has_video": video}


def audio_input_args(src: Path, audio_streams: int) -> list[str]:
    """ffmpeg input + mapping that takes every audio stream, mixed (not averaged) to one."""
    if audio_streams <= 1:
        return ["-i", str(src), "-vn"]
    labels = "".join(f"[0:a:{i}]" for i in range(audio_streams))
    return ["-i", str(src), "-filter_complex",
            f"{labels}amix=inputs={audio_streams}:duration=longest:normalize=0[mix]", "-map", "[mix]"]


def mix_audio(src: Path, dst: Path, audio_streams: int) -> None:
    """All audio streams mixed to one 16 kHz mono WAV, for files with several tracks (camera files
    often have a silent or scratch track first). Parakeet would otherwise hear only stream 1."""
    run_ffmpeg([*audio_input_args(src, audio_streams), "-ac", "1", "-ar", "16000",
                "-c:a", "pcm_s16le", str(dst)])


def make_audio_proxy(src: Path, dst: Path, audio_streams: int = 1) -> None:
    run_ffmpeg([*audio_input_args(src, audio_streams), "-ac", "1", "-c:a", "aac", "-b:a", "96k", str(dst)])


# --------------------------------------------------------------------------- engine

CHUNK_SECONDS, OVERLAP_SECONDS = 120.0, 15.0


class Engine:
    def __init__(self):
        self.model = None

    def ready(self) -> bool:
        return FAKE or self.model is not None

    def load(self, status_cb):
        if self.ready():
            return
        first = not (SUPPORT_DIR / "ready").exists()
        status_cb("First start: downloading the speech model (about 2.5 GB). This only happens once…"
                  if first else "Loading the speech model…")
        try:
            from parakeet_mlx import from_pretrained
            self.model = from_pretrained(MODEL_ID)
        except Exception as e:
            traceback.print_exc()
            if first:
                raise UserError("The speech model couldn't be downloaded. Check you're online, "
                                "then click Try again.") from e
            raise UserError("The speech model couldn't be loaded. Quit Curious Transcriber and open it "
                            "again. If that doesn't help, the details are in the log.") from e

    def transcribe(self, path: Path, progress_cb) -> list[dict]:
        """Returns a list of sentences: {start, end, text, words:[[word, start, end, conf], ...]}"""
        if FAKE:
            return fake_transcribe(path, progress_cb)
        # parakeet-mlx calls back with the END of the chunk it is about to process, so that
        # would read 100% during the last chunk. Count calls to get each chunk's start instead
        # (it steps through the audio by chunk - overlap samples).
        sr = self.model.preprocessor_config.sample_rate
        step = int(CHUNK_SECONDS * sr) - int(OVERLAP_SECONDS * sr)
        calls = [0]

        def on_chunk(end, total):
            progress_cb(min(calls[0] * step, total) / max(total, 1))
            calls[0] += 1

        result = self.model.transcribe(
            str(path), chunk_duration=CHUNK_SECONDS, overlap_duration=OVERLAP_SECONDS,
            chunk_callback=on_chunk,
        )
        sentences = []
        for s in result.sentences:
            words = tokens_to_words(s.tokens)
            if words:
                sentences.append({"start": s.start, "end": s.end, "text": s.text.strip(), "words": words})
        return sentences


def tokens_to_words(tokens) -> list[list]:
    words: list[list] = []
    for t in tokens:
        txt = t.text
        if not txt:
            continue
        if txt.startswith(" ") or not words:
            words.append([txt.strip(), t.start, t.end, [t.confidence]])
        else:  # continuation of the current word (sub-word piece or punctuation)
            words[-1][0] += txt
            words[-1][2] = t.end
            words[-1][3].append(t.confidence)
    out = []
    for w, s, e, confs in words:
        if not w:
            continue
        out.append([w, round(s, 3), round(e, 3), round(min(confs), 3)])
    return out


def fake_transcribe(path: Path, progress_cb) -> list[dict]:
    """Stand-in engine for testing the app without the model.

    It decodes the audio exactly as Parakeet does (parakeet-mlx's own load_audio) and
    returns nothing if that audio is silent, so tests see what the real model would hear.
    TRANSCRIBER_FAKE_CRASH=<text> kills the process part-way through any file whose path
    contains <text> (for testing crash recovery)."""
    crash = os.environ.get("TRANSCRIBER_FAKE_CRASH")
    import numpy as np
    try:
        from parakeet_mlx.audio import load_audio
    except Exception:   # MLX can't load on Linux test machines: same ffmpeg call as parakeet-mlx 0.8.0
        def load_audio(filename, sr):
            cmd = [FFMPEG, "-nostdin", "-i", str(filename), "-threads", "0", "-f", "s16le",
                   "-ac", "1", "-acodec", "pcm_s16le", "-ar", str(sr), "-"]
            p = subprocess.run(cmd, capture_output=True)
            if p.returncode != 0:
                raise RuntimeError(f"Failed to load audio: {p.stderr.decode(errors='replace')}")
            return np.frombuffer(p.stdout, np.int16).astype(np.float32) / 32768.0
    audio = np.array(load_audio(Path(path), 16000))
    silent = audio.size == 0 or float(np.abs(audio).max()) < 1e-3
    if silent:
        progress_cb(1.0)
        return []
    lines = [
        "So tell me a little bit about how the project started.",
        "Well, it began back in twenty nineteen when we were filming down on the coast.",
        "We had no budget, just two cameras and a borrowed drone.",
        "The light that morning was unbelievable, honestly the best we've ever had.",
        "And that's really what convinced the client to commission the full series.",
        "Looking back I think the constraints made us more creative, not less.",
    ]
    dur = media_duration(path) or 90.0
    sentences, t, i = [], 0.4, 0
    while t < dur - 2:
        text = lines[i % len(lines)]
        words = []
        for w in text.split():
            wd = 0.18 + 0.03 * len(w)
            conf = 0.45 if random.random() < 0.06 else 0.97
            words.append([w, round(t, 3), round(t + wd, 3), conf])
            t += wd + 0.05
        sentences.append({"start": words[0][1], "end": words[-1][2], "text": text, "words": words})
        t += 2.6 if i % 3 == 2 else 0.5
        i += 1
        progress_cb(min(t / dur, 1.0))
        if crash and crash in str(path) and t > dur / 2:
            print("TEST: simulated crash", flush=True)
            os._exit(1)
        time.sleep(0.05)
    return sentences


def group_paragraphs(sentences: list[dict]) -> list[dict]:
    paras: list[dict] = []
    for s in sentences:
        cur = paras[-1] if paras else None
        if (cur is None or s["start"] - cur["end"] > PARA_GAP
                or s["end"] - cur["start"] > PARA_MAX_SECONDS
                or len(cur["words"]) + len(s["words"]) > PARA_MAX_WORDS):
            paras.append({"start": s["start"], "end": s["end"], "speaker": "",
                          "text": s["text"], "words": list(s["words"]), "edited": False})
        else:
            cur["end"] = s["end"]
            cur["text"] += " " + s["text"]
            cur["words"].extend(s["words"])
    for p in paras:
        p["start"], p["end"] = round(p["start"], 3), round(p["end"], 3)
    return paras


# --------------------------------------------------------------------------- formatting

def tc(seconds: float, ms: bool = False) -> str:
    seconds = max(0.0, seconds)
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    if ms:
        return f"{h:02d}:{m:02d}:{s:02d},{int(round((seconds - int(seconds)) * 1000)) % 1000:03d}"
    return f"{h:02d}:{m:02d}:{s:02d}"


def _norm_word(w: str) -> str:
    return re.sub(r"[^\w']+", "", w.lower())


def para_word_timings(p: dict) -> list[tuple[str, float, float]]:
    """Word timings for a paragraph, adapted to the edited text if the user changed it.

    The edited words are aligned with the original ones: unchanged words keep their exact
    timings, and only words inside a changed run are spread over the time that run covers
    (the replaced words' span, or the gap an insertion sits in)."""
    orig = p.get("words") or []
    text_words = p["text"].split()
    if not text_words:
        return []
    if not orig:
        span = max(p["end"] - p["start"], 0.01)
        step = span / len(text_words)
        return [(w, p["start"] + i * step, p["start"] + (i + 1) * step) for i, w in enumerate(text_words)]
    if [w[0] for w in orig] == text_words:
        return [(tw, o[1], o[2]) for tw, o in zip(text_words, orig)]

    from difflib import SequenceMatcher
    sm = SequenceMatcher(None, [_norm_word(w[0]) for w in orig], [_norm_word(w) for w in text_words],
                         autojunk=False)
    out: list[tuple[str, float, float]] = []
    m = len(orig)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            out += [(text_words[j1 + k], orig[i1 + k][1], orig[i1 + k][2]) for k in range(j2 - j1)]
        elif tag in ("replace", "insert"):
            if tag == "replace":          # the time the replaced words took
                a, b = orig[i1][1], orig[i2 - 1][2]
            else:                         # the gap between the neighbouring original words
                a = orig[i1 - 1][2] if i1 > 0 else min(p["start"], orig[0][1])
                b = orig[i1][1] if i1 < m else max(p["end"], orig[-1][2])
            n = j2 - j1
            step = max(b - a, 0.0) / n
            out += [(text_words[j1 + k], a + k * step, a + (k + 1) * step) for k in range(n)]
        # "delete": those words are gone, and so is their time
    return [(w, round(s, 3), round(e, 3)) for w, s, e in out]


def build_srt(paras: list[dict], offset: float = 0.0) -> str:
    MAX_LINE, MAX_CHARS, MAX_DUR = 42, 84, 6.0
    cues = []
    for p in paras:
        cue: list[tuple[str, float, float]] = []
        words = para_word_timings(p)
        for idx, (w, s, e) in enumerate(words):
            if cue:
                text_len = len(" ".join(x[0] for x in cue)) + 1 + len(w)
                gap = s - cue[-1][2]
                if text_len > MAX_CHARS or e - cue[0][1] > MAX_DUR or gap > 0.8:
                    cues.append(cue)
                    cue = []
            cue.append((w, s, e))
            if re.search(r"[.!?]$", w) and len(" ".join(x[0] for x in cue)) > 20:
                cues.append(cue)
                cue = []
        if cue:
            cues.append(cue)
    # Cue times: in order, at least 0.7 s where there's room, never past the next cue's start.
    times = []
    for cue in cues:
        start = cue[0][1]
        if times and start < times[-1][0]:
            start = times[-1][0]
        times.append([start, max(cue[-1][2], start + 0.7)])
    for k in range(len(times) - 1):
        times[k][1] = max(times[k][0], min(times[k][1], times[k + 1][0]))
    out = []
    for i, (cue, (c_start, c_end)) in enumerate(zip(cues, times), 1):
        text = " ".join(x[0] for x in cue)
        if len(text) > MAX_LINE:  # split into two balanced lines
            words = text.split()
            best, best_diff = 1, 10**9
            for k in range(1, len(words)):
                a, b = " ".join(words[:k]), " ".join(words[k:])
                if max(len(a), len(b)) < best_diff:
                    best, best_diff = k, max(len(a), len(b))
            text = " ".join(words[:best]) + "\n" + " ".join(words[best:])
        start, end = c_start + offset, c_end + offset
        out.append(f"{i}\n{tc(start, True)} --> {tc(end, True)}\n{text}\n")
    return "\n".join(out)


def build_txt(t: dict) -> str:
    lines = [t["name"], f"Source: {t['source_name']}  ·  Duration: {tc(t.get('duration', 0))}", ""]
    for p in t["paragraphs"]:
        who = f"{p['speaker'].strip()}: " if p.get("speaker", "").strip() else ""
        lines.append(f"[{tc(p['start'])}] {who}{p['text'].strip()}")
        lines.append("")
    return "\n".join(lines)


_XML_BAD = re.compile("[^\x09\x0A\x0D\x20-\uD7FF\uE000-\uFFFD\U00010000-\U0010FFFF]")


def xml_safe(text) -> str:
    """Remove characters that Word/PDF (XML) can't hold, e.g. control characters from a file name."""
    return _XML_BAD.sub("", str(text))


def build_docx(t: dict, dest: Path) -> None:
    from docx import Document
    from docx.enum.text import WD_LINE_SPACING
    from docx.shared import Pt, RGBColor

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Arial"
    st.font.size = Pt(11)
    st.paragraph_format.space_after = Pt(10)
    st.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE

    h = doc.add_heading(xml_safe(t["name"]), level=1)
    for r in h.runs:
        r.font.name = "Arial"
    meta = doc.add_paragraph()
    mr = meta.add_run(xml_safe(
        f"Source: {t['source_name']}   ·   Duration: {tc(t.get('duration', 0))}   ·   "
        f"Transcribed {t['created'][:10]}"))
    mr.font.size = Pt(9)
    mr.font.color.rgb = RGBColor(0x77, 0x77, 0x77)

    for p in t["paragraphs"]:
        para = doc.add_paragraph()
        r = para.add_run(f"[{tc(p['start'])}]  ")
        r.bold = True
        r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(0x2B, 0x6C, 0xB0)
        if p.get("speaker", "").strip():
            sr = para.add_run(xml_safe(p["speaker"].strip().upper()) + ":  ")
            sr.bold = True
        para.add_run(xml_safe(p["text"].strip()))
    doc.save(str(dest))


PDF_FONTS = [  # (regular, bold): Mac first, then common Linux fonts for testing
    ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    ("/Library/Fonts/Arial.ttf", "/Library/Fonts/Arial Bold.ttf"),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
     "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
]


def pdf_fonts() -> tuple[str, str]:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont as RLTTFont
    if "CT-Regular" in pdfmetrics.getRegisteredFontNames():
        return "CT-Regular", "CT-Bold"
    for reg, bold in PDF_FONTS:
        if Path(reg).exists() and Path(bold).exists():
            try:
                pdfmetrics.registerFont(RLTTFont("CT-Regular", reg))
                pdfmetrics.registerFont(RLTTFont("CT-Bold", bold))
                return "CT-Regular", "CT-Bold"
            except Exception:
                continue
    return "Helvetica", "Helvetica-Bold"   # built in; covers Western European accents only


def build_pdf(t: dict, dest: Path) -> None:
    from xml.sax.saxutils import escape

    def x(text):
        return escape(xml_safe(text))
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    reg, bold = pdf_fonts()
    ink, muted, blue = colors.HexColor("#1A1612"), colors.HexColor("#77736E"), colors.HexColor("#2B6CB0")
    title_st = ParagraphStyle("t", fontName=bold, fontSize=18, leading=23, textColor=ink, spaceAfter=3)
    meta_st = ParagraphStyle("m", fontName=reg, fontSize=8.5, leading=12, textColor=muted)
    tc_st = ParagraphStyle("c", fontName=bold, fontSize=8.5, leading=16, textColor=blue)
    spk_st = ParagraphStyle("s", fontName=bold, fontSize=7.5, leading=10, textColor=ink)
    body_st = ParagraphStyle("b", fontName=reg, fontSize=10.5, leading=16, textColor=ink)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(reg, 7.5)
        canvas.setFillColor(muted)
        canvas.drawString(20 * mm, 12 * mm, xml_safe(t["name"])[:90])
        canvas.drawRightString(A4[0] - 20 * mm, 12 * mm, f"Page {doc.page}")
        canvas.restoreState()

    story = []
    logo = APP_DIR / "logo-print.png"
    if logo.exists():
        img = Image(str(logo), width=44 * mm, height=44 * mm * 120 / 649)
        img.hAlign = "LEFT"
        story += [img, Spacer(1, 7 * mm)]
    story.append(Paragraph(x(t["name"]), title_st))
    story.append(Paragraph(x(f"Source: {t['source_name']}   ·   Duration: {tc(t.get('duration', 0))}   ·   "
                             f"Transcribed {t['created'][:10]}"), meta_st))
    story.append(Spacer(1, 6 * mm))

    rows = []
    for p in t["paragraphs"]:
        left = [Paragraph(tc(p["start"]), tc_st)]
        if p.get("speaker", "").strip():
            left.append(Paragraph(x(p["speaker"].strip().upper()), spk_st))
        rows.append([left, Paragraph(x(p["text"].strip()), body_st)])
    if rows:
        # splitInRow: a paragraph longer than a page continues on the next page instead of
        # failing the whole PDF with a LayoutError.
        table = Table(rows, colWidths=[27 * mm, A4[0] - 40 * mm - 27 * mm], splitInRow=1, repeatRows=0)
        table.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (0, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
        ]))
        story.append(table)

    doc = SimpleDocTemplate(str(dest), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=18 * mm, bottomMargin=20 * mm, title=xml_safe(t["name"]),
                            author="Curious Transcriber")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


# --------------------------------------------------------------------------- store

def new_id() -> str:
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=10))


def safe_name(name: str) -> str:
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name).strip(" .")
    return name[:120] or "Transcript"


class Store:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.items: dict[str, dict] = {}
        self.lock = threading.RLock()
        self.queue: "queue.Queue[str]" = queue.Queue()
        self.engine_status = "Ready"
        self.engine_error = False
        self.engine_loading = True     # cleared by the worker once the model is loaded (or failed)
        self.last_poll = time.time()   # last time a page asked for /api/state
        self.uploads = 0               # uploads in progress
        for f in sorted(root.glob("*/transcript.json")):
            try:
                t = json.loads(f.read_text(encoding="utf-8"))
                # transcript.json is a file on disk anyone could edit: don't trust it blindly.
                if not isinstance(t, dict) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", str(t.get("id", ""))):
                    print(f"Skipping {f}: it doesn't look like a Curious Transcriber transcript.")
                    continue
                if t.get("hidden"):   # removed from the list; its folder is left alone
                    continue
                if not isinstance(t.get("paragraphs"), list):
                    t["paragraphs"] = []
                for k, v in (("created", ""), ("name", f.parent.name), ("status", "error"),
                             ("progress", 0), ("duration", 0), ("source_path", ""), ("uploaded", False),
                             ("source_name", f.parent.name), ("error", None), ("media_kind", "audio"),
                             ("media_path", "")):
                    t.setdefault(k, v)
                t["_dir"] = str(f.parent)
                if t["status"] not in ("done", "error"):
                    # Interrupted (quit, crash, power cut). Re-queue it once; if it was already
                    # interrupted before, it may be what crashes us, so stop and let the user decide.
                    src = Path(t.get("source_path") or "")
                    if not t.get("source_path") or not src.exists():
                        t["status"], t["error"] = "error", "Interrupted, and the original file is gone."
                    elif t.get("attempts", 0) >= 2:
                        t["status"], t["error"] = "error", "Interrupted. Click Try again."
                    else:
                        t["status"], t["progress"] = "queued", 0
                        self.queue.put(t["id"])
                    self.save(t, exports=False)
                self.items[t["id"]] = t
            except Exception:
                traceback.print_exc()
        self.clean_incoming()

    def clean_incoming(self) -> None:
        """Delete dropped-file copies that no transcript refers to any more (e.g. its folder was
        deleted in Finder, or an older version left them behind). Ones a failed transcript still
        needs for Try again are kept."""
        wanted = {str(Path(t["source_path"]).resolve()) for t in self.items.values() if t.get("source_path")}
        for d in (INCOMING_DIR, LEGACY_INCOMING_DIR):
            if not d.is_dir():
                continue
            for f in d.iterdir():
                if f.is_file() and str(f.resolve()) not in wanted:
                    try:
                        f.unlink()
                        print(f"Removed unused upload {f.name}")
                    except OSError:
                        traceback.print_exc()
        try:
            LEGACY_INCOMING_DIR.rmdir()   # only succeeds once it's empty
        except OSError:
            pass

    def folder_for(self, stem: str) -> Path:
        base = safe_name(stem)
        d, n = self.root / base, 2
        while d.exists():
            d, n = self.root / f"{base} ({n})", n + 1
        d.mkdir(parents=True)
        return d

    def add(self, source: Path, display_name: str, uploaded: bool) -> dict:
        display_name = re.sub(r"[\x00-\x1f\x7f]", "", display_name) or "Untitled"
        stem = Path(display_name).stem or "Untitled"
        d = self.folder_for(stem)
        t = {
            "id": new_id(), "name": stem, "source_name": display_name,
            "source_path": str(source), "uploaded": uploaded,
            "media_path": "", "media_kind": "audio",
            "created": datetime.now().isoformat(timespec="seconds"),
            "status": "queued", "progress": 0, "error": "", "duration": 0,
            "paragraphs": [], "_dir": str(d),
        }
        with self.lock:
            self.items[t["id"]] = t
            self.save(t, exports=False)
        self.queue.put(t["id"])
        return t

    def remove(self, tid: str) -> None:
        """Take a transcript off the list. Its folder and files stay where they are: it is only
        marked hidden in its transcript.json so it isn't loaded again."""
        with self.lock:
            t = self.items.get(tid)
            if not t:
                return
            if t["status"] in ("preparing", "loading", "transcribing"):
                raise UserError("This file is being transcribed right now. Wait for it to finish, then remove it.")
            t["hidden"] = True
            self.save(t, exports=False)
            del self.items[tid]   # the worker skips queued ids that are no longer here
        src = Path(t.get("source_path") or "")
        if t.get("uploaded") and t.get("source_path") and is_incoming_copy(src):
            try:   # our own copy of a dropped file; nothing can use it now
                src.unlink()
            except OSError:
                pass

    def save(self, t: dict, exports: bool = True) -> None:
        d = Path(t["_dir"])
        d.mkdir(parents=True, exist_ok=True)
        data = {k: v for k, v in t.items() if not k.startswith("_")}
        tmp = d / "transcript.json.tmp"
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(d / "transcript.json")
        if exports and t["status"] == "done":
            self.write_exports(t)

    def export_paths(self, t: dict) -> dict[str, Path]:
        d, n = Path(t["_dir"]), safe_name(t["name"])
        return {"docx": d / f"{n}.docx", "pdf": d / f"{n}.pdf", "srt": d / f"{n}.srt", "txt": d / f"{n}.txt"}

    def write_exports(self, t: dict) -> list[str]:
        """Write each export file. A failure in one never stops the others, the save, or the job."""
        paths, failed = self.export_paths(t), []
        builders = {
            "docx": lambda p: build_docx(t, p),
            "pdf": lambda p: build_pdf(t, p),
            "srt": lambda p: p.write_text(build_srt(t["paragraphs"]), encoding="utf-8"),
            "txt": lambda p: p.write_text(build_txt(t), encoding="utf-8"),
        }
        for fmt, build in builders.items():
            try:
                build(paths[fmt])
            except Exception:
                print(f"Could not write {fmt} for {t['name']!r}:")
                traceback.print_exc()
                failed.append(fmt)
        return failed

    def busy(self) -> bool:
        with self.lock:
            active = any(t["status"] in ("queued", "preparing", "loading", "transcribing")
                         for t in self.items.values())
        return active or self.uploads > 0 or not self.queue.empty() or self.engine_loading

    def summary(self, t: dict) -> dict:
        return {k: t[k] for k in ("id", "name", "source_name", "status", "progress", "error",
                                  "created", "duration", "media_kind")} | {"folder": t["_dir"]}


# --------------------------------------------------------------------------- worker

def is_incoming_copy(path: Path) -> bool:
    """True if path is a file in our own uploads folder (current or pre-1.2 location)."""
    try:
        parent = path.resolve().parent
    except OSError:
        return False
    return any(parent == d.resolve() for d in (INCOMING_DIR, LEGACY_INCOMING_DIR))


class KeepAwake:
    """Stops the Mac idle-sleeping while there is work to do (caffeinate -i), and only then.
    -w ties caffeinate to this process, so it can't outlive us if we crash."""

    def __init__(self):
        self.proc = None
        self.exe = shutil.which("caffeinate")

    def hold(self):
        if self.exe and (self.proc is None or self.proc.poll() is not None):
            try:
                self.proc = subprocess.Popen([self.exe, "-i", "-w", str(os.getpid())])
            except OSError:
                self.proc = None

    def release(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
        self.proc = None


def worker(store: Store, engine: Engine) -> None:
    def engine_msg(msg):
        store.engine_status = msg
    try:  # load the model straight away, so it's ready by the time a file is added
        engine.load(engine_msg)
        (SUPPORT_DIR / "ready").touch()
    except Exception as e:
        traceback.print_exc()
        store.engine_status, store.engine_error = friendly_error(e), True
    else:
        store.engine_status, store.engine_error = "Ready", False
    finally:
        store.engine_loading = False
    awake = KeepAwake()
    while True:
        if store.queue.empty():
            awake.release()
        tid = store.queue.get()
        t = store.items.get(tid)
        if not t or t["status"] == "done" or t.get("hidden"):
            continue
        awake.hold()
        mixed = None
        try:
            src = Path(t["source_path"])
            t["progress"], t["error"] = 0, ""
            # Record the attempt on disk before starting, so a crash part-way is noticed next time.
            t["status"], t["attempts"] = "preparing", t.get("attempts", 0) + 1
            store.save(t, exports=False)
            if not engine.ready():
                t["status"] = "loading"
                engine.load(engine_msg)
                store.engine_status, store.engine_error = "Ready", False

            t["status"] = "preparing"
            info = probe(src)
            t["duration"] = round(info["duration"], 2)
            audio_in = src
            if info["audio_streams"] > 1:
                work = SUPPORT_DIR / "work"
                work.mkdir(parents=True, exist_ok=True)
                mixed = work / f"{t['id']}.wav"
                mix_audio(src, mixed, info["audio_streams"])
                audio_in = mixed

            # Review media: the original if the browser can likely play it (the page falls back
            # to an audio proxy if it can't), else a small audio proxy. With several audio
            # streams a browser would play only the first, so use the mixed proxy.
            d = Path(t["_dir"])
            if not t["uploaded"] and src.suffix.lower() in PLAYABLE and info["audio_streams"] == 1:
                t["media_path"] = str(src)
                t["media_kind"] = "video" if info["has_video"] else "audio"
            else:
                proxy = d / "review-audio.m4a"
                make_audio_proxy(audio_in, proxy)
                t["media_path"], t["media_kind"] = str(proxy), "audio"

            t["status"] = "transcribing"
            started = time.time()

            def progress_cb(frac):
                t["progress"] = round(min(max(frac, 0), 1) * 100, 1)

            sentences = engine.transcribe(audio_in, progress_cb)
            t["paragraphs"] = group_paragraphs(sentences)
            t["elapsed"] = round(time.time() - started, 1)
            t["status"], t["progress"] = "done", 100
            store.save(t)
            if t["uploaded"] and is_incoming_copy(src):
                # the copy we received from the browser isn't needed any more. Only ever delete
                # files in our own uploads folder, whatever transcript.json says.
                try:
                    src.unlink()
                except OSError:
                    pass
                t["source_path"] = ""
                store.save(t, exports=False)
            print(f"✓ {t['name']}: {tc(t['duration'])} transcribed in {t['elapsed']}s")
        except Exception as e:
            print(f"✗ {t['name']}: {e!r}")
            traceback.print_exc()
            t["status"], t["error"] = "error", friendly_error(e)
            if engine.ready():
                store.engine_status, store.engine_error = "Ready", False
            try:
                store.save(t, exports=False)
            except OSError:
                traceback.print_exc()
        finally:
            if mixed is not None:
                mixed.unlink(missing_ok=True)


# --------------------------------------------------------------------------- http

def pick_files_mac() -> list[str]:
    script = [
        'tell application "System Events"', "activate",
        'set fs to choose file with prompt "Choose audio or video to transcribe" with multiple selections allowed',
        "end tell",
        'set out to ""',
        "repeat with f in fs", "set out to out & POSIX path of f & linefeed", "end repeat",
        "return out",
    ]
    args = ["osascript"]
    for line in script:
        args += ["-e", line]
    p = subprocess.run(args, capture_output=True, text=True)
    if p.returncode != 0:
        if "(-128)" in p.stderr:          # the user pressed Cancel
            return []
        print(f"File picker failed ({p.returncode}): {p.stderr.strip()}")
        if "(-1743)" in p.stderr or "Not authorized" in p.stderr:
            raise UserError("macOS blocked the file picker. Allow Curious Transcriber under System Settings → "
                            "Privacy & Security → Automation, or drag files onto the window instead.")
        raise UserError("The file picker couldn't open. You can drag files onto the window instead.")
    return [l for l in p.stdout.splitlines() if l.strip()]


def make_handler(store: Store):
    ui_path = APP_DIR / "ui.html"

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        # helpers
        def send_json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_bytes(self, body: bytes, ctype: str, filename: str | None = None):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if filename:
                self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(filename)}")
            self.end_headers()
            self.wfile.write(body)

        def read_json(self):
            try:
                data = json.loads(getattr(self, "_body", b"") or b"{}")
            except ValueError:
                return {}
            return data if isinstance(data, dict) else {}

        def item(self, tid):
            t = store.items.get(tid)
            if not t:
                self.send_json({"error": "not found"}, 404)
            return t

        def local_only(self) -> bool:
            # Blocks other web pages from driving this app: DNS rebinding (Host must be ours) and
            # cross-site requests, including pages on other localhost ports (Origin must be this
            # exact host and port). Requests with no Origin (curl, the launcher) are allowed.
            host_header = (self.headers.get("Host") or "").strip().lower()
            host = host_header.rsplit(":", 1)[0] if ":" in host_header else host_header
            if host not in ("127.0.0.1", "localhost"):
                self.send_json({"error": "forbidden"}, 403)
                return False
            origin = self.headers.get("Origin")
            if self.command == "POST" and origin is not None:
                o = urlparse(origin.strip().lower())
                if o.scheme != "http" or o.netloc != host_header:
                    self.send_json({"error": "forbidden"}, 403)
                    return False
            return True

        # routes
        def do_GET(self):
            try:
                self.route_get()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                traceback.print_exc()
                try:
                    msg = str(e) if isinstance(e, UserError) else (
                        "Something went wrong. The details are in ~/Library/Logs/Curious Transcriber.log.")
                    self.send_json({"error": msg}, 500)
                except OSError:
                    pass

        def route_get(self):
            if not self.local_only():
                return
            u = urlparse(self.path)
            q = parse_qs(u.query)
            parts = [unquote(p) for p in u.path.strip("/").split("/") if p]
            if not parts:
                return self.send_bytes(ui_path.read_bytes(), "text/html; charset=utf-8")
            if parts == ["api", "ping"]:
                return self.send_json({"app": "curious-transcriber", "version": APP_VERSION,
                                       "busy": store.busy()})
            if len(parts) == 1 and parts[0] in ("logo.svg", "mark.svg"):
                return self.send_bytes((APP_DIR / parts[0]).read_bytes(), "image/svg+xml")
            if parts == ["api", "state"]:
                store.last_poll = time.time()
                with store.lock:
                    items = sorted(store.items.values(), key=lambda t: t["created"], reverse=True)
                    return self.send_json({
                        "items": [store.summary(t) for t in items],
                        "engine": store.engine_status, "engineError": store.engine_error,
                        "lowConfidence": LOW_CONFIDENCE,
                        "output": str(store.root),
                        "fake": FAKE, "canPick": IS_MAC, "model": MODEL_ID,
                    })
            if len(parts) == 3 and parts[:2] == ["api", "item"]:
                t = self.item(parts[2])
                if t:
                    return self.send_json(store.summary(t) | {"paragraphs": t["paragraphs"],
                                                              "elapsed": t.get("elapsed")})
                return
            if len(parts) == 2 and parts[0] == "media":
                t = self.item(parts[1])
                if t:
                    return self.serve_file(Path(t["media_path"]))
                return
            if len(parts) == 3 and parts[0] == "export":
                t = self.item(parts[1])
                if not t:
                    return
                fmt, n = parts[2], safe_name(t["name"])
                if fmt == "txt":
                    return self.send_bytes(build_txt(t).encode(), "text/plain; charset=utf-8", f"{n}.txt")
                if fmt == "srt":
                    return self.send_bytes(build_srt(t["paragraphs"]).encode(), "application/x-subrip", f"{n}.srt")
                if fmt == "docx":
                    p = store.export_paths(t)["docx"]
                    build_docx(t, p)
                    return self.send_bytes(p.read_bytes(),
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document", f"{n}.docx")
                if fmt == "pdf":
                    p = store.export_paths(t)["pdf"]
                    try:
                        build_pdf(t, p)
                    except Exception as e:
                        traceback.print_exc()
                        raise UserError("The PDF couldn't be created. The Word, .srt and .txt files are fine.") from e
                    return self.send_bytes(p.read_bytes(), "application/pdf", f"{n}.pdf")
                if fmt == "copy":
                    return self.send_bytes(build_txt(t).encode(), "text/plain; charset=utf-8")
            self.send_json({"error": "not found"}, 404)

        def serve_file(self, path: Path):
            if not path or not path.is_file():
                return self.send_json({"error": "media missing"}, 404)
            size = path.stat().st_size
            ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            if path.suffix.lower() == ".mov":
                ctype = "video/quicktime"
            start, end = 0, size - 1
            rng = self.headers.get("Range")
            m = re.fullmatch(r"\s*bytes=(\d*)-(\d*)\s*", rng) if rng else None
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    if m.group(2):
                        end = min(int(m.group(2)), size - 1)
                else:  # suffix range: the last N bytes
                    start = max(size - int(m.group(2)), 0)
                    if int(m.group(2)) == 0:
                        start = size
                if start >= size or start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:  # no Range, or one we don't understand: send the whole file
                self.send_response(200)
            length = end - start + 1
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            try:
                with open(path, "rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = f.read(min(1 << 20, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            u = urlparse(self.path)
            parts = [unquote(p) for p in u.path.strip("/").split("/") if p]
            if parts != ["api", "upload"]:
                # Always consume the body, whatever the route does with it. Unread bytes would
                # otherwise be glued onto the next request on this keep-alive connection.
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    n = 0
                if n > 20 * 1024 * 1024:
                    self.close_connection = True
                    return self.send_json({"error": "Request too large"}, 413)
                self._body = self.rfile.read(n) if n > 0 else b""
            elif not self.local_only():
                self.close_connection = True   # don't leave an unread upload body on the connection
                return
            if parts != ["api", "upload"] and not self.local_only():
                return
            try:
                if parts == ["api", "upload"]:
                    return self.upload()
                if parts == ["api", "pick"]:
                    if not IS_MAC:
                        return self.send_json({"error": "Only on macOS"}, 400)
                    added = []
                    try:
                        picked = pick_files_mac()
                    except UserError as e:
                        return self.send_json({"error": str(e)}, 500)
                    for p in picked:
                        path = Path(p)
                        if path.is_file():
                            added.append(store.add(path, path.name, uploaded=False)["id"])
                    return self.send_json({"added": added})
                if len(parts) == 4 and parts[:2] == ["api", "item"] and parts[3] == "save":
                    t = self.item(parts[2])
                    if not t:
                        return
                    data = self.read_json()
                    with store.lock:
                        old_exports = store.export_paths(t)
                        new_name = re.sub(r"[\x00-\x1f\x7f]", "", str(data.get("name") or "")).strip()
                        if new_name:
                            t["name"] = new_name[:120]
                        for edit in data.get("paragraphs", []):
                            i = edit["index"]
                            if 0 <= i < len(t["paragraphs"]):
                                p = t["paragraphs"][i]
                                if "text" in edit:
                                    new = re.sub(r"\s+", " ", edit["text"]).strip()
                                    if new != p["text"]:
                                        p["text"], p["edited"] = new, True
                                if "speaker" in edit:
                                    p["speaker"] = edit["speaker"].strip()[:60]
                        store.save(t)
                        # Renamed: the exports were just written under the new name, so remove
                        # the ones with the old name (only ever our own export files).
                        for fmt, new_path in store.export_paths(t).items():
                            old = old_exports[fmt]
                            if old != new_path and old.exists() and new_path.exists():
                                try:
                                    old.unlink()
                                except OSError:
                                    traceback.print_exc()
                    return self.send_json({"ok": True})
                if len(parts) == 4 and parts[:2] == ["api", "item"] and parts[3] == "remove":
                    if self.item(parts[2]):
                        try:
                            store.remove(parts[2])
                        except UserError as e:
                            return self.send_json({"error": str(e)}, 409)
                        return self.send_json({"ok": True})
                    return
                if len(parts) == 4 and parts[:2] == ["api", "item"] and parts[3] == "retry":
                    t = self.item(parts[2])
                    if t:
                        if t.get("source_path") and Path(t["source_path"]).exists():
                            t["status"], t["progress"], t["error"], t["attempts"] = "queued", 0, "", 0
                            store.queue.put(t["id"])
                            return self.send_json({"ok": True})
                        return self.send_json({"error": "Original file is no longer available."}, 400)
                    return
                if len(parts) == 4 and parts[:2] == ["api", "item"] and parts[3] == "fallback-media":
                    # The browser couldn't play the review media (codec, or the file is gone).
                    t = self.item(parts[2])
                    if not t:
                        return
                    proxy = Path(t["_dir"]) / "review-audio.m4a"
                    src = Path(t.get("source_path") or "")
                    if t.get("media_path") == str(proxy) and proxy.is_file() and not t.get("source_path"):
                        return self.send_json({"error": "The review audio can't be played."}, 409)
                    if not t.get("source_path") or not src.is_file():
                        where = t.get("source_path") or t.get("source_name", "")
                        return self.send_json({"error": f"Original file not found at {where}. "
                                               "Reconnect the drive to review against the media."}, 404)
                    try:
                        info = probe(src)
                        make_audio_proxy(src, proxy, info["audio_streams"])
                    except Exception as e:
                        traceback.print_exc()
                        return self.send_json({"error": friendly_error(e)}, 500)
                    with store.lock:
                        t["media_path"], t["media_kind"] = str(proxy), "audio"
                        store.save(t, exports=False)
                    return self.send_json({"ok": True, "media_kind": "audio"})
                if len(parts) == 4 and parts[:2] == ["api", "item"] and parts[3] == "reveal":
                    t = self.item(parts[2])
                    if t:
                        fmt = self.read_json().get("fmt")
                        target = store.export_paths(t).get(fmt) if fmt else None
                        if target is not None:
                            failed = store.write_exports(t)
                            if fmt in failed:
                                label = {"pdf": "PDF", "docx": "Word document"}.get(fmt, fmt)
                                return self.send_json({"error": f"The {label} couldn't be created. "
                                                       "The details are in the log."}, 500)
                        if IS_MAC:
                            if target and target.exists():
                                subprocess.Popen(["open", str(target)])
                            else:
                                subprocess.Popen(["open", t["_dir"]])
                        return self.send_json({"ok": True, "path": str(target or t["_dir"])})
                    return
                if FAKE and parts == ["api", "test", "add-path"]:
                    # Test mode only: what the macOS file picker does, without osascript.
                    path = Path(self.read_json().get("path", ""))
                    if not path.is_file():
                        return self.send_json({"error": "no such file"}, 400)
                    return self.send_json({"id": store.add(path, path.name, uploaded=False)["id"]})
                if parts == ["api", "quit"]:
                    self.send_json({"ok": True})
                    threading.Thread(target=lambda: (time.sleep(0.3), shutdown_now()), daemon=True).start()
                    return
                if parts == ["api", "open-window"]:
                    # The launcher asks for this when the app is opened while already running,
                    # so there is one list of browsers (open_window) rather than two.
                    open_window(f"http://127.0.0.1:{self.server.server_port}/")
                    return self.send_json({"ok": True})
                if parts == ["api", "open-output"]:
                    if IS_MAC:
                        subprocess.Popen(["open", str(store.root)])
                    return self.send_json({"ok": True})
            except Exception as e:
                traceback.print_exc()
                return self.send_json({"error": str(e)}, 500)
            self.send_json({"error": "not found"}, 404)

        def upload(self):
            name = unquote(self.headers.get("X-Filename") or "upload.bin")
            name = Path(name).name
            if Path(name).suffix.lower() not in MEDIA_EXT:
                # still accept it, ffmpeg may cope, but warn in the log
                print(f"Note: unusual file type {name}")
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0:
                self.close_connection = True
                return self.send_json({"error": f"{name} looks empty, so it wasn't added."}, 400)
            INCOMING_DIR.mkdir(parents=True, exist_ok=True)
            dest = INCOMING_DIR / f"{new_id()}-{safe_name(name)}"
            received = 0
            store.uploads += 1
            try:
                with open(dest, "wb") as f:
                    while received < length:
                        chunk = self.rfile.read(min(4 << 20, length - received))
                        if not chunk:
                            break
                        f.write(chunk)
                        received += len(chunk)
            except OSError as e:
                store.uploads -= 1
                dest.unlink(missing_ok=True)
                self.close_connection = True
                print(f"Upload of {name} failed: {e!r}")
                msg = (f"There isn't enough disk space to add {name}." if getattr(e, "errno", None) == 28
                       else f"{name} couldn't be added ({e.strerror or e}).")
                return self.send_json({"error": msg}, 507 if getattr(e, "errno", None) == 28 else 500)
            store.uploads -= 1
            if received < length:
                # The connection dropped part-way: don't transcribe half a file as if it were whole.
                dest.unlink(missing_ok=True)
                self.close_connection = True
                print(f"Upload of {name} was cut off ({received} of {length} bytes); discarded.")
                try:
                    return self.send_json({"error": f"Adding {name} was interrupted. Please try again."}, 400)
                except OSError:
                    return
            t = store.add(dest, name, uploaded=True)
            self.send_json({"id": t["id"]})

    return H


APP_BROWSERS = ["Google Chrome", "Microsoft Edge", "Brave Browser", "Arc", "Chromium", "Vivaldi"]


def open_window(url: str) -> None:
    """Open the page in its own app-style window if a Chromium browser is installed, else the default browser."""
    if IS_MAC and os.environ.get("TRANSCRIBER_BROWSER") != "default":
        for name in APP_BROWSERS:
            for base in ("/Applications", str(Path.home() / "Applications")):
                if Path(base, f"{name}.app").exists():
                    if name == "Arc":  # Arc has no app mode
                        subprocess.Popen(["open", "-a", name, url])
                    else:
                        subprocess.Popen(["open", "-na", name, "--args", f"--app={url}",
                                          "--window-size=1440,900"])
                    return
    webbrowser.open(url)


def bind_server(handler) -> ThreadingHTTPServer:
    """Use TRANSCRIBER_PORT if set; otherwise the first free port from 8765 up."""
    fixed = os.environ.get("TRANSCRIBER_PORT")
    ports = [int(fixed)] if fixed else list(range(8765, 8815))
    last = None
    for port in ports:
        try:
            return ThreadingHTTPServer(("127.0.0.1", port), handler)
        except OSError as e:
            last = e
    raise SystemExit(f"Couldn't find a free port to run on ({last}).")


def write_port_file(port: int) -> None:
    tmp = PORT_FILE.with_suffix(".tmp")
    tmp.write_text(f"{port}\n", encoding="utf-8")
    tmp.replace(PORT_FILE)


def remove_port_file(port: int) -> None:
    """Remove the port file, but only if it's still ours (a newer server may have replaced it)."""
    try:
        if PORT_FILE.read_text(encoding="utf-8").strip() == str(port):
            PORT_FILE.unlink()
    except OSError:
        pass


def idle_watch(store: "Store") -> None:
    while True:
        time.sleep(min(20, IDLE_EXIT_SECONDS / 4))
        if not store.busy() and time.time() - store.last_poll > IDLE_EXIT_SECONDS:
            print(f"No window open for {IDLE_EXIT_SECONDS / 60:g} minutes and nothing to do; stopping.", flush=True)
            shutdown_now()


def shutdown_now() -> None:
    """Exit straight away (from any thread), tidying up the port file first."""
    remove_port_file(SERVER_PORT)
    os._exit(0)


SERVER_PORT = 0


def self_check() -> None:
    """uv run app.py --self-check : checks subtitle timing after edits (no model needed)."""
    words = [[f"w{i}", round(i * 0.5, 3), round(i * 0.5 + 0.4, 3), 0.9] for i in range(40)]
    base = {"start": 0.0, "end": 19.9, "speaker": "", "words": words}

    def srt_times(srt):
        f = lambda x: (lambda h, m, sec: int(h) * 3600 + int(m) * 60 + float(sec.replace(",", ".")))(*x.split(":"))
        return [tuple(map(f, b.split("\n")[1].split(" --> "))) for b in srt.strip().split("\n\n")]

    def no_overlap(p):
        t = srt_times(build_srt([p]))
        assert all(t[k][1] <= t[k + 1][0] + 1e-9 for k in range(len(t) - 1)), f"overlapping cues: {t}"
        assert all(s <= e for s, e in t), f"cue ends before it starts: {t}"

    # 1. Delete the first half: the remaining words keep their real times.
    p = dict(base, text=" ".join(f"w{i}" for i in range(20, 40)))
    got = {w: s for w, s, e in para_word_timings(p)}
    assert got["w20"] == 10.0 and got["w39"] == 19.5, got
    no_overlap(p)
    # 2. Insert a sentence: unchanged words don't move, new words have distinct times in the gap.
    ins = "and this is a whole new sentence that was typed in".split()
    p = dict(base, text=" ".join([f"w{i}" for i in range(20)] + ins + [f"w{i}" for i in range(20, 40)]))
    tim = para_word_timings(p)
    for w, s, e in tim:
        if re.fullmatch(r"w\d+", w):
            assert s == int(w[1:]) * 0.5, (w, s)
    new = [(s, e) for w, s, e in tim if not re.fullmatch(r"w\d+", w)]
    assert len(set(new)) == len(new) and all(9.9 <= s <= e <= 10.0 + 1e-9 for s, e in new), new
    no_overlap(p)
    # 3. Replace words and fix punctuation/case: matched words keep their times.
    p = dict(base, text="W0, " + " ".join(f"w{i}" for i in range(1, 5)) + " CHANGED WORDS " +
             " ".join(f"w{i}" for i in range(7, 40)) + ".")
    got = para_word_timings(p)
    assert got[0][1] == 0.0 and got[5][0] == "CHANGED" and got[5][1] == 2.5 and got[-1][1] == 19.5, got[:8]
    no_overlap(p)
    # 4. Unchanged text: timings exactly as recognised.
    p = dict(base, text=" ".join(w[0] for w in words))
    assert [(s, e) for _, s, e in para_word_timings(p)] == [(w[1], w[2]) for w in words]
    print("Self-check passed: subtitle timing after edits is correct.")


def main():
    if "--self-check" in sys.argv:
        self_check()
        return
    global FFMPEG, SERVER_PORT
    if IS_MAC and platform.machine() != "arm64" and not FAKE:
        print("This app needs an Apple Silicon Mac (M1 or newer).")
        sys.exit(1)
    FFMPEG = setup_ffmpeg()
    SUPPORT_DIR.mkdir(parents=True, exist_ok=True)
    store = Store(OUT_ROOT)
    engine = Engine()
    threading.Thread(target=worker, args=(store, engine), daemon=True).start()
    threading.Thread(target=idle_watch, args=(store,), daemon=True).start()
    print(f"Starting at {datetime.now():%Y-%m-%d %H:%M}", flush=True)
    server = bind_server(make_handler(store))
    port = SERVER_PORT = server.server_address[1]
    write_port_file(port)
    atexit.register(remove_port_file, port)
    signal.signal(signal.SIGTERM, lambda *a: shutdown_now())
    url = f"http://127.0.0.1:{port}/"
    print(f"\n  Curious Transcriber is running at {url}")
    print(f"  Transcripts are saved in {OUT_ROOT}\n")
    if os.environ.get("TRANSCRIBER_NO_BROWSER") != "1":
        threading.Timer(0.8, lambda: open_window(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nBye.")


if __name__ == "__main__":
    main()
