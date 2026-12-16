# ListenerMeeting
Local real-time audio recording and transcription for Windows using OpenAI Whisper. Capture microphone, system audio, or both, with Indonesian and English language support.


LISTENER - quick start (Windows)

1. Use the Python 3.14 virtual environment you already created:
   cd /d "D:\New folder"
   .venv\Scripts\activate.bat

2. Install dependencies (if already installed, this is quick):
   python -m pip install -r requirements-listener.txt

3. Copy listener.py into D:\New folder.

4. List audio devices:
   python listener.py --list-devices

5. Choose one mode:
   Heard from microphone / room:
     python listener.py --mode=heard --lang=indonesia
   Capture laptop/system output (UN WebVC / Cisco audio):
     python listener.py --mode=output --lang=english
   Capture microphone + laptop output together:
     python listener.py --mode=both --lang=english

Language options: indonesia, english
Mode options: heard, output, both

Optional device selection:
   python listener.py --mode=heard --lang=english --mic "Microphone"
   python listener.py --mode=output --lang=english --device "Headphones"

Model options: tiny, base, small, medium. Default: small.
For English and Indonesian use multilingual models (small/base), NOT base.en.
First run downloads the selected Whisper model. Internet is needed for first download.

Output files are saved in .\recordings\ as WAV and TXT.
Press Ctrl+C to stop cleanly and flush the transcription queue.

Mode meanings:
- heard: records microphone input (room/people physically audible to the mic).
- output: records Windows playback loopback (audio coming from apps to selected output).
- both: records both sources mixed to mono. If using both, headset is recommended to reduce acoustic echo.

Important:
- The selected Windows audio device is opened when recording starts. Do not switch devices mid-session.
- 'output' can record application audio even when you wear headphones, provided that headphones are the selected Windows output.
- Muting Windows output or setting volume to zero may mute loopback capture depending on driver.
- This script records/transcribes locally; keep meeting recording rules and consent in mind.
- Live transcription is chunked (15-second batches), not word-by-word captions.
- If the transcription queue fills, WAV capture continues but a gap may appear in the live TXT; re-transcribe WAV afterward.

