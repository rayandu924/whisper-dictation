#!/usr/bin/env python3
"""
Whisper Daemon - Keeps model in memory for instant transcription
Uses GPU (CUDA) and supports real-time streaming transcription
"""

import os
import sys
import warnings

# Suppress ONNX Runtime DRM warning (GPU works fine via CUDA)
os.environ["ONNXRUNTIME_DISABLE_DRM"] = "1"
warnings.filterwarnings("ignore", message=".*device_discovery.*")

# Add cuDNN library path
NVIDIA_LIB = os.path.expanduser("~/.local/lib/python3.12/site-packages/nvidia")
cudnn_lib = os.path.join(NVIDIA_LIB, "cudnn/lib")
cublas_lib = os.path.join(NVIDIA_LIB, "cublas/lib")
ld_path = os.environ.get("LD_LIBRARY_PATH", "")
os.environ["LD_LIBRARY_PATH"] = f"{cudnn_lib}:{cublas_lib}:{ld_path}"

import socket
import signal
import threading
import subprocess
import tempfile
import time
from pathlib import Path

# Socket path for IPC
SOCKET_PATH = "/tmp/whisper-daemon.sock"
PID_FILE = "/tmp/whisper-daemon.pid"

# Global model (loaded once, kept in memory)
model = None
model_lock = threading.Lock()

def load_model():
    """Load Whisper model - tries GPU first, falls back to CPU"""
    global model
    from faster_whisper import WhisperModel

    # Try GPU first (with cuDNN), fallback to CPU
    for device, compute in [("cuda", "int8"), ("cpu", "int8")]:
        try:
            print(f"Loading Whisper model on {device.upper()}...", file=sys.stderr)
            model = WhisperModel(
                "small",
                device=device,
                compute_type=compute,
                num_workers=4 if device == "cpu" else 2
            )
            # Test the model with a dummy transcription
            import io
            import wave
            import numpy as np

            # Create 1 second of silence to test
            wav_buffer = io.BytesIO()
            with wave.open(wav_buffer, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                wav_file.writeframes(np.zeros(16000, dtype=np.int16).tobytes())
            wav_buffer.seek(0)

            # Quick test transcription
            list(model.transcribe(wav_buffer, language="fr"))

            print(f"Model loaded and tested on {device.upper()}!", file=sys.stderr)
            return
        except Exception as e:
            print(f"{device.upper()} failed: {e}", file=sys.stderr)
            if device == "cpu":
                raise  # No more fallbacks

    raise RuntimeError("Failed to load model on any device")

def transcribe_audio(audio_path: str, language: str = "fr") -> str:
    """Transcribe audio file using pre-loaded model"""
    global model

    with model_lock:
        try:
            segments, info = model.transcribe(
                audio_path,
                language=language,
                beam_size=1,           # Fast, minimal accuracy loss
                temperature=0.0,       # Deterministic
                vad_filter=True,       # Skip silence
                vad_parameters=dict(
                    threshold=0.5,
                    min_speech_duration_ms=200,
                    min_silence_duration_ms=100
                ),
                word_timestamps=False,  # Faster without word-level timing
                condition_on_previous_text=False  # Faster, prevents hallucination loops
            )

            text = " ".join([s.text.strip() for s in segments])
            return text.strip()
        except Exception as e:
            return f"ERROR: {str(e)}"

# ============ STREAMING TRANSCRIPTION ============
# Transcrit en parallèle pendant l'enregistrement

streaming_sessions = {}  # session_id -> {thread, results, audio_path, stop_flag}

def streaming_worker(session_id: str, audio_path: str, language: str = "fr"):
    """Thread qui transcrit le fichier audio au fur et à mesure qu'il grandit"""
    global model, streaming_sessions
    import wave
    import io

    session = streaming_sessions.get(session_id)
    if not session:
        return

    CHUNK_SECONDS = 2.0  # Transcrit toutes les 2 secondes (équilibre vitesse/précision)
    SAMPLE_RATE = 16000
    BYTES_PER_SAMPLE = 2
    CHUNK_BYTES = int(CHUNK_SECONDS * SAMPLE_RATE * BYTES_PER_SAMPLE)

    processed_bytes = 0
    results = []

    while not session["stop"]:
        try:
            if not os.path.exists(audio_path):
                time.sleep(0.3)
                continue

            file_size = os.path.getsize(audio_path)

            # Nouveau chunk disponible ?
            if file_size - processed_bytes >= CHUNK_BYTES:
                # Lire le chunk
                with open(audio_path, 'rb') as f:
                    f.seek(processed_bytes)
                    chunk_data = f.read(CHUNK_BYTES)

                # Convertir en WAV en mémoire
                wav_buffer = io.BytesIO()
                with wave.open(wav_buffer, 'wb') as wav_file:
                    wav_file.setnchannels(1)
                    wav_file.setsampwidth(2)
                    wav_file.setframerate(SAMPLE_RATE)
                    wav_file.writeframes(chunk_data)
                wav_buffer.seek(0)

                # Transcrire
                with model_lock:
                    try:
                        segments, _ = model.transcribe(
                            wav_buffer,
                            language=language,
                            beam_size=1,
                            temperature=0.0,
                            vad_filter=True,
                            word_timestamps=False,
                            condition_on_previous_text=False
                        )
                        text = " ".join([s.text.strip() for s in segments]).strip()
                        if text:
                            results.append(text)
                            # Coller le texte en arrière-plan (non-bloquant)
                            def paste_text(t):
                                subprocess.run(["xclip", "-selection", "clipboard"], input=(t + " ").encode(), check=False)
                                time.sleep(0.05)
                                subprocess.run(["xdotool", "key", "--clearmodifiers", "ctrl+shift+v"], check=False)
                            threading.Thread(target=paste_text, args=(text,), daemon=True).start()
                            print(f"[Stream] Chunk {len(results)}: {text[:40]}...", file=sys.stderr)
                    except Exception as e:
                        print(f"[Stream] Chunk error: {e}", file=sys.stderr)

                processed_bytes += CHUNK_BYTES

            time.sleep(0.3)

        except Exception as e:
            print(f"[Stream] Error: {e}", file=sys.stderr)
            time.sleep(0.5)

    # Stocker les résultats et le nombre de bytes traités
    session["results"] = results
    session["processed_bytes"] = processed_bytes
    print(f"[Stream] Worker stopped. {len(results)} chunks transcribed.", file=sys.stderr)

def start_streaming(session_id: str, audio_path: str, language: str = "fr"):
    """Démarre la transcription streaming en background"""
    global streaming_sessions

    session = {
        "stop": False,
        "results": [],
        "processed_bytes": 0,
        "audio_path": audio_path,
        "language": language
    }
    streaming_sessions[session_id] = session

    thread = threading.Thread(target=streaming_worker, args=(session_id, audio_path, language))
    thread.daemon = True
    thread.start()
    session["thread"] = thread

    return "STARTED"

def stop_streaming(session_id: str) -> str:
    """Arrête le streaming et retourne le texte complet"""
    global model, streaming_sessions
    import wave
    import io

    session = streaming_sessions.get(session_id)
    if not session:
        return "ERROR: Session not found"

    # Signaler l'arrêt
    session["stop"] = True
    if "thread" in session:
        session["thread"].join(timeout=2)

    audio_path = session["audio_path"]
    processed_bytes = session.get("processed_bytes", 0)
    results = session.get("results", [])

    # Transcrire le reste du fichier (la dernière partie non traitée)
    try:
        if os.path.exists(audio_path):
            file_size = os.path.getsize(audio_path)
            remaining = file_size - processed_bytes

            if remaining > 3200:  # Au moins 0.1s d'audio (16000 * 2 * 0.1)
                with open(audio_path, 'rb') as f:
                    f.seek(processed_bytes)
                    remaining_data = f.read()

                # Convertir en WAV
                wav_buffer = io.BytesIO()
                with wave.open(wav_buffer, 'wb') as wav_file:
                    wav_file.setnchannels(1)
                    wav_file.setsampwidth(2)
                    wav_file.setframerate(16000)
                    wav_file.writeframes(remaining_data)
                wav_buffer.seek(0)

                start = time.time()
                with model_lock:
                    segments, _ = model.transcribe(
                        wav_buffer,
                        language=session.get("language", "fr"),
                        beam_size=1,
                        temperature=0.0,
                        vad_filter=True,
                        word_timestamps=False,
                        condition_on_previous_text=False
                    )
                    final_text = " ".join([s.text.strip() for s in segments]).strip()
                    if final_text:
                        results.append(final_text)
                        # Coller le dernier morceau (non-bloquant)
                        def paste_final(t):
                            subprocess.run(["xclip", "-selection", "clipboard"], input=t.encode(), check=False)
                            time.sleep(0.05)
                            subprocess.run(["xdotool", "key", "--clearmodifiers", "ctrl+shift+v"], check=False)
                        threading.Thread(target=paste_final, args=(final_text,), daemon=True).start()
                    elapsed = time.time() - start
                    print(f"[Stream] Final chunk ({remaining} bytes) in {elapsed:.2f}s: {final_text[:40] if final_text else '(empty)'}...", file=sys.stderr)

    except Exception as e:
        print(f"[Stream] Final chunk error: {e}", file=sys.stderr)

    # Nettoyer la session
    del streaming_sessions[session_id]

    # Retourner le texte complet
    full_text = " ".join(results).strip()
    return full_text

def handle_client(conn):
    """Handle client request"""
    try:
        data = conn.recv(4096).decode('utf-8').strip()

        if data.startswith("TRANSCRIBE:"):
            audio_path = data.split(":", 1)[1]
            start = time.time()
            result = transcribe_audio(audio_path)
            elapsed = time.time() - start
            print(f"Transcribed in {elapsed:.2f}s: {result[:50]}...", file=sys.stderr)
            conn.sendall(result.encode('utf-8'))

        elif data.startswith("STREAM_START:"):
            # Format: STREAM_START:session_id:audio_path[:language]
            parts = data.split(":", 3)
            session_id = parts[1]
            audio_path = parts[2]
            language = parts[3] if len(parts) > 3 else "fr"
            result = start_streaming(session_id, audio_path, language)
            conn.sendall(result.encode('utf-8'))

        elif data.startswith("STREAM_STOP:"):
            # Format: STREAM_STOP:session_id
            session_id = data.split(":", 1)[1]
            start = time.time()
            result = stop_streaming(session_id)
            elapsed = time.time() - start
            print(f"[Stream] Total stop time: {elapsed:.2f}s", file=sys.stderr)
            conn.sendall(result.encode('utf-8'))

        elif data == "PING":
            conn.sendall(b"PONG")

        elif data == "QUIT":
            conn.sendall(b"BYE")
            os._exit(0)

        else:
            conn.sendall(b"ERROR: Unknown command")

    except Exception as e:
        try:
            conn.sendall(f"ERROR: {str(e)}".encode('utf-8'))
        except:
            pass
    finally:
        conn.close()

def run_server():
    """Main server loop"""
    # Clean up old socket
    if os.path.exists(SOCKET_PATH):
        os.unlink(SOCKET_PATH)

    # Write PID
    with open(PID_FILE, 'w') as f:
        f.write(str(os.getpid()))

    # Create Unix socket
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(SOCKET_PATH)
    server.listen(5)
    os.chmod(SOCKET_PATH, 0o666)

    print(f"Whisper daemon listening on {SOCKET_PATH}", file=sys.stderr)

    # Handle shutdown gracefully
    def shutdown(signum, frame):
        print("\nShutting down...", file=sys.stderr)
        server.close()
        if os.path.exists(SOCKET_PATH):
            os.unlink(SOCKET_PATH)
        if os.path.exists(PID_FILE):
            os.unlink(PID_FILE)
        sys.exit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    while True:
        try:
            conn, _ = server.accept()
            # Handle each client in a thread (though typically sequential)
            thread = threading.Thread(target=handle_client, args=(conn,))
            thread.daemon = True
            thread.start()
        except Exception as e:
            if "closed" not in str(e).lower():
                print(f"Error: {e}", file=sys.stderr)

def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        # Quick check if daemon is running
        if os.path.exists(SOCKET_PATH):
            try:
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.connect(SOCKET_PATH)
                sock.sendall(b"PING")
                response = sock.recv(1024)
                sock.close()
                if response == b"PONG":
                    print("running")
                    sys.exit(0)
            except:
                pass
        print("stopped")
        sys.exit(1)

    # Load model into memory
    load_model()

    # Start server
    run_server()

if __name__ == "__main__":
    main()
