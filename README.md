# Whisper Dictation

Speech-to-text dictation system for Linux using OpenAI Whisper with GPU acceleration.

## Features

- **GPU Accelerated**: Uses CUDA for fast transcription (~0.5-2s for 30s of audio)
- **Daemon Mode**: Model stays in GPU memory for instant transcription
- **Push-to-Talk**: Use a dedicated key (G6/F18) to start/stop recording
- **Toggle Mode**: Press once to start, press again to stop
- **Auto-paste**: Transcribed text is automatically pasted into the active application

## Requirements

- Linux (tested on Ubuntu 24.04)
- NVIDIA GPU with CUDA support
- Python 3.10+
- PulseAudio

## Installation

```bash
# Install dependencies
pip install --break-system-packages faster-whisper
pip install --break-system-packages pynput

# Install CUDA libraries (for GPU support)
pip install --break-system-packages nvidia-cudnn-cu12==8.9.7.29
pip install --break-system-packages ctranslate2==4.4.0

# Install system dependencies
sudo apt install ffmpeg xclip xdotool

# Copy scripts
cp whisper-daemon.py ~/.local/bin/
cp whisper-daemon-start.sh ~/.local/bin/
cp whisper-fr ~/.local/bin/
cp whisper-ptt ~/.local/bin/
chmod +x ~/.local/bin/whisper-*

# Install systemd services
cp whisper-daemon.service ~/.config/systemd/user/
cp whisper-ptt.service ~/.config/systemd/user/

# Enable and start services
systemctl --user daemon-reload
systemctl --user enable whisper-daemon.service whisper-ptt.service
systemctl --user start whisper-daemon.service whisper-ptt.service
```

## Usage

### With dedicated key (G6/F18)
1. Press G6 to start recording
2. Speak
3. Press G6 again to stop and transcribe
4. Text is automatically pasted

### With Alt+D (legacy)
1. Press Alt+D to start recording
2. Speak
3. Press Alt+D again to stop and transcribe

## Configuration

### Corsair K55 RGB Keyboard
If you have a Corsair K55, install `ckb-next` to remap the G6 key to F18:

```bash
sudo add-apt-repository ppa:tatokis/ckb-next
sudo apt install ckb-next
```

Then configure G6 to send F18 in the ckb-next GUI.

## Files

- `whisper-daemon.py` - Main daemon that keeps the Whisper model in GPU memory
- `whisper-daemon-start.sh` - Wrapper script that sets up CUDA libraries
- `whisper-fr` - Toggle script for Alt+D shortcut
- `whisper-ptt` - Push-to-talk script for G6/F18 key
- `whisper-daemon.service` - Systemd service for the daemon
- `whisper-ptt.service` - Systemd service for push-to-talk

## License

MIT
