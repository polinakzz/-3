"""
Audio I/O — STT via SpeechRecognition (Google Web Speech API),
TTS via gTTS.

transcribe(path)        → str | None  — OGG/Opus voice file → Russian text
listen_microphone()     → str | None  — live mic input → Russian text (PyAudio)
synthesize(text)        → str         — Russian text → temp .mp3 path
"""
import logging
import os
import shutil
import subprocess
import tempfile

import speech_recognition as sr

logger = logging.getLogger(__name__)
_recognizer = sr.Recognizer()


def _find_ffmpeg() -> str | None:
    """Return path to ffmpeg binary.

    Priority:
    1. System PATH
    2. Common Windows install locations
    3. imageio-ffmpeg bundled binary (installed via pip)
    """
    found = shutil.which('ffmpeg')
    if found:
        return found
    for candidate in [
        r'C:\ffmpeg\bin\ffmpeg.exe',
        r'C:\Program Files\ffmpeg\bin\ffmpeg.exe',
        r'C:\Program Files (x86)\ffmpeg\bin\ffmpeg.exe',
        r'C:\tools\ffmpeg\bin\ffmpeg.exe',
    ]:
        if os.path.exists(candidate):
            return candidate
    # imageio-ffmpeg ships a bundled ffmpeg binary — use it if available
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    return None


def _ogg_to_wav(ogg_path: str) -> str:
    """Convert OGG/Opus voice file to 16-kHz mono WAV via ffmpeg subprocess."""
    wav_path = os.path.splitext(ogg_path)[0] + '.wav'
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError(
            'ffmpeg не найден. Установите пакет imageio-ffmpeg:\n'
            '  pip install imageio-ffmpeg'
        )
    result = subprocess.run(
        [ffmpeg, '-y', '-i', ogg_path,
         '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1', wav_path],
        capture_output=True,
    )
    if result.returncode != 0:
        stderr = result.stderr.decode(errors='replace')
        raise RuntimeError(f'ffmpeg error (code {result.returncode}):\n{stderr}')
    logger.debug('ffmpeg → %s', wav_path)
    return wav_path


def transcribe(path: str) -> str | None:
    """Transcribe an OGG/Opus voice file to Russian text."""
    wav_path = None
    try:
        wav_path = _ogg_to_wav(path)
        with sr.AudioFile(wav_path) as source:
            _recognizer.adjust_for_ambient_noise(source, duration=0.2)
            audio = _recognizer.record(source)
        text = _recognizer.recognize_google(audio, language='ru-RU')
        logger.info('Transcribed: %r', text)
        return text.strip() or None
    except sr.UnknownValueError:
        logger.warning('Google Speech: audio not recognized (unclear speech).')
        return None
    except sr.RequestError as exc:
        logger.error('Google Speech API error: %s', exc)
        return None
    except RuntimeError as exc:
        # ffmpeg/pydub setup errors — show in log clearly
        logger.error('Voice conversion error: %s', exc)
        return None
    except Exception as exc:
        logger.error('Transcription failed: %s', exc, exc_info=True)
        return None
    finally:
        if wav_path and os.path.exists(wav_path):
            try:
                os.unlink(wav_path)
            except Exception:
                pass


def listen_microphone(timeout: int = 5) -> str | None:
    """Record from microphone (requires PyAudio) and recognize Russian speech."""
    try:
        with sr.Microphone() as source:
            _recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = _recognizer.listen(source, timeout=timeout, phrase_time_limit=10)
        text = _recognizer.recognize_google(audio, language='ru-RU')
        return text.strip() or None
    except sr.WaitTimeoutError:
        return None
    except sr.UnknownValueError:
        return None
    except Exception as exc:
        logger.error('Microphone recognition failed: %s', exc)
        return None


def synthesize(text: str) -> str:
    """Convert Russian text to speech; return path to a temporary .mp3 file."""
    from gtts import gTTS
    tts = gTTS(text=text, lang='ru')
    tmp = tempfile.NamedTemporaryFile(suffix='.mp3', delete=False)
    tts.save(tmp.name)
    return tmp.name
