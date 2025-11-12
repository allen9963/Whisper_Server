import torch
import numpy as np
from pyannote.audio import Model
from pyannote.audio.core.inference import Inference
import torchaudio
from pyannote.audio.pipelines.clustering import AgglomerativeClustering, BaseClustering
from pyannote.audio.pipelines import VoiceActivityDetection
from pyannote.audio.utils.signal import Binarize
from pyannote.core.feature import SlidingWindowFeature, SlidingWindow
from utils import read_audio, measure_rms
import torch
from faster_whisper import WhisperModel
import numpy as np
import os
import time



# load whisper model
device = "cuda" if torch.cuda.is_available() else "cpu"
default_compute = "float16" if device in ("cuda", "metal") else "int8"
whisper_model = WhisperModel(
        "large-v3",
        device=device,
        compute_type=default_compute,
    )

# step 1: VAD
# 1) 載入 segmentation 模型（你可以換成你在用的 community-1 的 segmentation 款）
seg_model = Model.from_pretrained("pyannote/segmentation-3.0")  # 或你的 ckpt
print(f"Main Function seg_model.specifications: {seg_model.specifications}")
# seg_infer = Inference(seg_model,duration=10.0,step=1.0,device=torch.device("cuda"))  # 預設會做 10s window、1s hop 等 sliding
to_vad = lambda o: np.max(o, axis=2, keepdims=True) # <-- select the max of three speaker slot output:(num_chunk, num_frame, 1)
# seg_infer = Inference(seg_model,skip_aggregation=False,device=torch.device("cuda"), pre_aggregation_hook=to_vad)  # 預設會做 10s window、1s hop 等 sliding
seg_infer = Inference(seg_model,skip_aggregation=False,device=torch.device("cpu"))  # 預設會做 10s window、1s hop 等 sliding




wav_folder = f"audio_data\\"
files = os.listdir(wav_folder)
final_str = ""
overlap_audio_data = []
overlap_ms = 0.3
for file in files:
    time1 = time.time()
    print(f"=========================={file} Start ==========================")
    # WAV = ".\\audio_wav\\speaker_mix_diarization_woman10dB.wav"  # 16kHz mono TestFile2_speech.wav
    WAV = f"audio_data\\{file}"  # 16kHz mono TestFile2_speech.wav
    waveform, sample_rate = torchaudio.load(WAV)
    # assert sample_rate == 16000 and waveform.ndim == 1
    print(f"waveform.shape: {waveform.shape}")
    print(waveform.shape[1])
    print(f"sample_rate: {sample_rate}")
    segmentations = seg_infer(
        {"waveform": waveform, "sample_rate": sample_rate})  # -> SlidingWindowFeature, shape ~ (T, Smax)
    print(f"Main Function segmentations.data.shape: {segmentations.data.shape}")
    segmentations = to_vad(segmentations)
    print(f"Main Function segmentations.data.shape: {segmentations.data.shape}")

    activations = Inference.aggregate(  # <-- input: (num_chunk, num_frame, 1), output: (), 把多個 chunk 的輸出拼接回整條音訊的連續時間軸
        segmentations,
        seg_infer.model.receptive_field,  # (duration: 0.0619375, step: 0.016875)
        hamming=True,  # hamming window
        missing=0.0,
        skip_average=False,  # average all the value in hamming window
    )
    print(f"Main Function activations.data.shape: {activations.data.shape}")
    print(f"Main Function activations.data: {activations.data}")
    binarize = Binarize(onset=0.6, min_duration_off=0.0)
    speech = binarize(activations)
    print(f"Main Function speech: {speech}")
    # with open("audio_seg_data_binarize.txt", "w") as f:
    #     for i in speech:
    #         f.write(f"{i}\n")
    speech_timestamps = []
    if len(speech) > 0:
        min_duration_on = 0.2
        print(speech.get_timeline()[0].start)
        for i in speech.get_timeline():
            start = round(i.start, 3)
            if start * sample_rate > waveform.shape[1]:
                break
            end = round(i.end, 3)
            if end * sample_rate > waveform.shape[1]:
                end = waveform.shape[1] / sample_rate
            if not speech_timestamps:
                speech_timestamps.append([start, end])
            else:
                if start - speech_timestamps[-1][1] < min_duration_on:
                    speech_timestamps[-1][1] = end
                else:
                    speech_timestamps.append([start, end])
    print(speech_timestamps)
    # print(wav.shape[0])
    if len(speech_timestamps) == 0:
        time2 = time.time()
        print(f"Cost time: {time2 - time1}")
        print(f"=========================={file} Finished ==========================")
        continue
    languages = whisper_model.detect_language(waveform.cpu().numpy())
    max_lang, max_prob = max(languages[2], key=lambda x: x[1])
    print(f"max_lang = {max_lang}, max_prob = {max_prob}")



    result_segments = []
    valid_segments = []

    if max_prob > 0.65:
        for i,t in enumerate(speech_timestamps):
            start_idx = int(max(0, t['start'] * sample_rate))
            end_idx = int(min(waveform.shape[0], t['end'] * sample_rate))
            seg_dB = measure_rms(waveform[start_idx:end_idx].cpu().numpy())
            if seg_dB > -34:
                print(f"Region{i} seg_dB = {seg_dB}")
                segments, info = whisper_model.transcribe(
                        waveform[start_idx:end_idx].cpu().numpy(),
                        task="transcribe",  # "transcribe" or "translate"
                        language=max_lang,
                        no_speech_threshold=0.5,
                        log_prob_threshold=-0.7,
                        hallucination_silence_threshold=0.5,
                    )
                for seg in segments:
                    print(f"whisper output txt = {seg.text.strip()}")
                    final_str += seg.text.strip() + " | "
    time2 = time.time()
    print(f"Cost time: {time2-time1}")
    print(f"=========================={file} Finished ==========================")
print(f"Final string = {final_str}")
# ------------------------------------------------new test end
