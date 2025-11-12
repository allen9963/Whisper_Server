import torchaudio
import torch
import numpy as np
from faster_whisper import WhisperModel
import librosa


def read_audio(path: str, sampling_rate: int = 16000) -> tuple[torch.Tensor, int]:
    # 1️⃣ 讀檔
    wav, sr = torchaudio.load(path)
    # print(wav.shape)
    # 2️⃣ 若非單聲道，取平均（轉 mono）
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    # wav = wav / torch.max(torch.abs(wav)) # Peak normalize
    # print(wav.shape)
    # 3️⃣ 若取樣率不同，重取樣
    if sr != sampling_rate:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=sampling_rate)
        wav = resampler(wav)
        sr = sampling_rate
    # wav = wav / torch.max(torch.abs(wav))
    # print(wav.squeeze(0).shape)
    return wav.squeeze(0), sr

def measure_rms(audio_seg) -> float:
    rms = np.sqrt(np.mean(audio_seg ** 2))
    db = 20 * np.log10(rms + 1e-6)
    return db

def whisper_model_init(model_name: str) -> WhisperModel:
    # load whisper model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    default_compute = "float16" if device in ("cuda", "metal") else "int8"
    whisper_model = WhisperModel(
        model_name,
        device=device,
        compute_type=default_compute,
    )
    return whisper_model

def peak_normalize(wav: torch.Tensor) -> torch.Tensor:
    return wav / torch.max(torch.abs(wav))

def speech_band_energy_ratio(y, sr):
    S = np.abs(librosa.stft(y))**2
    freqs = librosa.fft_frequencies(sr=sr)
    speech_band = (freqs >= 300) & (freqs <= 3000)
    total_energy = np.sum(S)
    speech_energy = np.sum(S[speech_band])
    return speech_energy / (total_energy + 1e-9)