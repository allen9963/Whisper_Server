from faster_whisper import WhisperModel
import torch
import os
import librosa
import numpy as np
from torch.ao.nn.quantized.functional import threshold

device = "cuda" if torch.cuda.is_available() else "cpu"
default_compute = "float16" if device in ("cuda", "metal") else "int8"
model = WhisperModel(
        "large-v3",
        device=device,
        compute_type=default_compute,
    )
# filepath = "test_1.wav"
# segments, info = model.transcribe(
#         filepath,
#         language="zh",
#         task="transcribe",  # "transcribe" or "translate"
#         vad_filter=True,
#         vad_parameters={
#             "threshold": 0.7,
#             "neg_threshold": 0.6,
#             "min_speech_duration_ms": 320,
#             "min_silence_duration_ms": 500
#         }
#     )
files = os.listdir("audio_data1\\")
print(files)
str = ""
for file in files:
    print(f"Processing {file}")
    y, sr = librosa.load(f"audio_data1\\{file}", sr=None)
    segments, info = model.transcribe(
            f"audio_data1\\{file}",
            task="transcribe",  # "transcribe" or "translate"
            no_speech_threshold=0.5,
            log_prob_threshold=-0.7,
            hallucination_silence_threshold=0.5,
            vad_filter=True,
            vad_parameters={
                "threshold": 0.7,
                "min_speech_duration_ms": 320,
                "min_silence_duration_ms": 700,
                "speech_pad_ms": 400
            },

        )
    # print(list(segments))
    # Build result
    result_segments = []
    valid_segments = []

    for seg in segments:
        # print(f"timestep: {[seg.start, seg.end]}text: {seg.text.strip()}")
        start, end = seg.start, seg.end

        audio_seg = y[int(start * sr):int(end * sr)]
        rms = np.sqrt(np.mean(audio_seg ** 2))
        db = 20 * np.log10(rms + 1e-6)
        print(f"timestep: {[seg.start, seg.end]}text: {seg.text.strip()} dB: {db}")
        if db > -33:
            valid_segments.append(seg.text.strip())
            # print(f"timestep: {[seg.start, seg.end]}text: {seg.text.strip()} dB: {db}")
            str += seg.text.strip() + " | "
        # print("-----------------")
    print("-----------------")
print(f"Final string = {str}")
    # print(valid_segments)
    # for seg in segments:
    #     result_segments.append({
    #         "id": seg.id,
    #         "start": seg.start,
    #         "end": seg.end,
    #         "text": seg.text.strip()
    #     })
    # print(result_segments)