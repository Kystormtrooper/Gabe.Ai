# Guppy

Local chat app with optional voice I/O and optional ESP32 glove gesture input.

## Raspberry Pi 5 notes

You have two workable setups:

### Option A: Run Guppy on the Pi (glove plugs into the Pi)

- Glove is read over serial via `/gesture` or by mapping gestures to commands.
- Use `VOICE_OUT_BACKEND=piper` (recommended on Linux) or `pyttsx3` if installed/configured.

Common OS packages on Raspberry Pi OS (bookworm):
- `sudo apt-get update`
- `sudo apt-get install -y python3-venv portaudio19-dev`

Python deps you’ll likely need:
- `pip install -r requirements.txt`
- `pip install -r requirements.voice.txt`
- `pip install pyserial`

Enable glove input:
- `export GESTURE_IN=1`
- `export GESTURE_SERIAL_PORT=/dev/ttyACM0` (or `/dev/ttyUSB0`)
- `export GESTURE_SERIAL_BAUD=115200`
- In Guppy: `/glove on`, then `/gesture`

### Option B: Pi reads the glove; your PC runs Guppy (recommended)

Run a small relay on the Pi that reads serial and sends gesture codes over UDP to your PC:
- On the Pi: `python -m gesture.relay --serial-port /dev/ttyACM0 --udp-host <PC_IP> --udp-port 5555`
- On the PC: set `GESTURE_IN=1`, then in Guppy:
  - `/glove backend udp`
  - `/glove udp 0.0.0.0 5555`
  - `/gesture`

This keeps hardware + realtime I/O on the Pi, and heavier model work on the PC.

## Gesture audio defaults (your speaker vs Gabriel headphones)

Goal: gesture sounds always play to the speaker unless muted; Gabriel voice goes to headphones.

Recommended approach:
- Run `gesture/appliance.py` on the Pi as an always-on process. It reads serial and plays `.wav` clips.
- Use `/gestureaudio mute on|off` in Guppy to toggle a shared state flag (`.guppy_state.json`).
- Route gesture WAV playback to a specific sink with `GESTURE_AUDIO_SINK` (PulseAudio/PipeWire sink name).
- Route Gabriel voice to a different sink (best via Piper; pyttsx3 uses the system default).

Run appliance mode:
- `export GESTURE_IN=1`
- `export GESTURE_IN_BACKEND=serial`
- `export GESTURE_SERIAL_PORT=/dev/ttyACM0`
- `export GESTURE_SOUNDS_FILE=./gesture_sounds.json`
- `python gesture/appliance.py`

