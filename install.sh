#!/bin/bash
# Whisper Dictation - Installation Script

set -e

echo "=== Installing Whisper Dictation ==="

# Install Python dependencies
echo "Installing Python dependencies..."
pip install --break-system-packages faster-whisper pynput 2>/dev/null || pip install faster-whisper pynput

# Install CUDA libraries for GPU support
echo "Installing CUDA libraries..."
pip install --break-system-packages nvidia-cudnn-cu12==8.9.7.29 ctranslate2==4.4.0 2>/dev/null || \
pip install nvidia-cudnn-cu12==8.9.7.29 ctranslate2==4.4.0

# Install system dependencies
echo "Installing system dependencies..."
sudo apt install -y ffmpeg xclip xdotool libnotify-bin pulseaudio-utils

# Create directories
mkdir -p ~/.local/bin
mkdir -p ~/.config/systemd/user

# Copy scripts
echo "Installing scripts..."
cp whisper-daemon.py ~/.local/bin/
cp whisper-daemon-start.sh ~/.local/bin/
cp whisper-fr ~/.local/bin/
cp whisper-ptt ~/.local/bin/
chmod +x ~/.local/bin/whisper-*

# Copy systemd services
echo "Installing systemd services..."
cp whisper-daemon.service ~/.config/systemd/user/
cp whisper-ptt.service ~/.config/systemd/user/

# Reload and enable services
echo "Enabling services..."
systemctl --user daemon-reload
systemctl --user enable whisper-daemon.service whisper-ptt.service
systemctl --user start whisper-daemon.service whisper-ptt.service

echo ""
echo "=== Installation complete! ==="
echo ""
echo "Usage:"
echo "  - Press G6 (or the key sending '-') to start recording"
echo "  - Press G6 again to stop and transcribe"
echo "  - Text is automatically pasted"
echo ""
echo "For Corsair keyboards, install ckb-next to remap G6 to F18:"
echo "  sudo add-apt-repository ppa:tatokis/ckb-next"
echo "  sudo apt install ckb-next"
