# Curious Transcriber

Fast, private transcription for Apple Silicon Macs (M1 or newer) running macOS 14 Sonoma or later.
Drop in audio or video, get a timecoded transcript to review, then export it to Word, PDF, subtitles (.srt) or plain text.
Speech recognition is NVIDIA's Parakeet model, running on the Mac's own GPU. Nothing is uploaded.

**[⬇ Download Curious Transcriber for Mac](https://github.com/lksfocus/curious-transcriber/raw/main/download/Curious-Transcriber-mac.zip)** (version 1.2, needs an M1 Mac or newer with macOS 14 or later)

## Install (once per Mac)

1. Unzip the download and drag **Curious Transcriber** into your **Applications** folder.
2. Double-click it. macOS will say it can't check the app for malicious software. Click **Done**.
3. Open **System Settings → Privacy & Security**, scroll down, and click **Open Anyway** next to Curious Transcriber.
   (On older macOS you can instead right-click the app and choose **Open**.)
4. The first start takes a few minutes. It sets up Python and downloads the speech model (about 2.5 GB).
   A notification tells you it's working, and your browser opens when it's ready. After that it starts in seconds and works offline.

## Day to day

1. Open **Curious Transcriber**. It opens in your browser.
2. Add files: audio (WAV, MP3, M4A, AAC, FLAC, AIFF) or video (MP4, MOV, MXF, MTS, MKV…).
   - **Choose files…**: best for camera files. Nothing is copied, and you can **watch the video** while reviewing.
   - **Drag and drop** onto the window: quick for audio, reviewed against the audio only.
   Several at once is fine. They're transcribed in order.
3. Review: click a **timecode** to play from there, **⌘-click a word** to jump to it, **Esc** plays/pauses, **⌥←/→** skips 3s.
   Words with a **wavy underline** are ones the model was unsure of. Type straight into the text to fix it, and add
   **speaker names** beside each paragraph. Edits save automatically.
4. Use it: **Open in Word** · **PDF** · **Copy text** (with timecodes, ready for Claude/ChatGPT/email) · **Subtitles .srt**
   (Premiere Pro, DaVinci Resolve, Final Cut, YouTube).

Each transcript gets its own folder in **Documents → Transcripts** with the `.docx`, `.pdf`, `.srt` and `.txt`, kept up to date as you edit.
**Remove from list** takes a transcript off the list; its folder and files stay in Documents → Transcripts.
Click **Quit** at the bottom left when you're done. Opening the app while it's already running just brings the page back.

## Good to know

- Timecodes count from the start of the file, not the camera's source timecode.
- English plus 24 European languages, detected automatically.
- Parakeet doesn't tell speakers apart; that's what the speaker boxes are for.
- If something goes wrong, the log is at `~/Library/Logs/Curious Transcriber.log`.

## For developers

The app is a small Python server (`Curious Transcriber.app/Contents/Resources/app.py`) plus one web page (`ui.html`),
run with [uv](https://docs.astral.sh/uv/). Run it from source with `uv run --locked app.py` in that folder (exact library versions are in `app.py.lock`);
`uv run --locked app.py --self-check` runs the built-in checks.
Set `TRANSCRIBER_FAKE=1` to test the interface without the model (works on any OS).
Options: `TRANSCRIBER_OUTPUT` (save folder), `TRANSCRIBER_PORT` (default: the first free port from 8765), `TRANSCRIBER_MODEL`.
Logo and icon source files are in `brand/`.

Speech model: [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) (CC-BY-4.0), via
[parakeet-mlx](https://github.com/senstella/parakeet-mlx).
