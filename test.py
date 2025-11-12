# from faster_whisper import WhisperModel
# import torch
# import os
# import librosa
# import numpy as np
# from torch.ao.nn.quantized.functional import threshold
#
# device = "cuda" if torch.cuda.is_available() else "cpu"
# default_compute = "float16" if device in ("cuda", "metal") else "int8"
# model = WhisperModel(
#         "large-v3",
#         device=device,
#         compute_type=default_compute,
#     )
# # filepath = "test_1.wav"
# # segments, info = model.transcribe(
# #         filepath,
# #         language="zh",
# #         task="transcribe",  # "transcribe" or "translate"
# #         vad_filter=True,
# #         vad_parameters={
# #             "threshold": 0.7,
# #             "neg_threshold": 0.6,
# #             "min_speech_duration_ms": 320,
# #             "min_silence_duration_ms": 500
# #         }
# #     )
# files = os.listdir("audio_data\\")
# print(files)
# str = ""
# for file in files:
#     print(f"Processing {file}")
#     y, sr = librosa.load(f"audio_data\\{file}", sr=None)
#     # segments, info = model.transcribe(
#     #         f"audio_data1\\{file}",
#     #         task="transcribe",  # "transcribe" or "translate"
#     #         no_speech_threshold=0.5,
#     #         log_prob_threshold=-0.7,
#     #         hallucination_silence_threshold=0.5,
#     #         vad_filter=True,
#     #         vad_parameters={
#     #             "threshold": 0.7,
#     #             "min_speech_duration_ms": 320,
#     #             "min_silence_duration_ms": 700,
#     #             "speech_pad_ms": 400
#     #         },
#     #
#     #     )
#     # segments, info = model.transcribe(
#     #     f"audio_data\\{file}",
#     #     task="transcribe",  # "transcribe" or "translate"
#     #     vad_filter=True,
#     #     vad_parameters={"min_silence_duration_ms": 500}
#     # )
#
#     segments, info = model.transcribe(
#         f"audio_data\\{file}",
#         beam_size=3,
#         task="transcribe",  # "transcribe" or "translate"
#         no_speech_threshold=0.5,
#         # log_prob_threshold=-0.7,
#         hallucination_silence_threshold=0.1,
#         temperature=0.0,
#         vad_filter=True,
#         vad_parameters={
#             "threshold": 0.7,
#             # "neg_threshold": 0.6,
#             "min_speech_duration_ms": 320,
#             "min_silence_duration_ms": 200,
#             "speech_pad_ms": 200,
#         }
#     )
#
#     # print(list(segments))
#     # Build result
#     result_segments = []
#     valid_segments = []
#
#     for seg in segments:
#         # print(f"timestep: {[seg.start, seg.end]}text: {seg.text.strip()}")
#         start, end = seg.start, seg.end
#
#         audio_seg = y[int(start * sr):int(end * sr)]
#         rms = np.sqrt(np.mean(audio_seg ** 2))
#         db = 20 * np.log10(rms + 1e-6)
#         print(f"timestep: {[seg.start, seg.end]}text: {seg.text.strip()} dB: {db}")
#         # if db > -33:
#         #     valid_segments.append(seg.text.strip())
#         #     # print(f"timestep: {[seg.start, seg.end]}text: {seg.text.strip()} dB: {db}")
#         #     str += seg.text.strip() + " | "
#         # # print("-----------------")
#         # print(seg.text.strip())
#         str += seg.text.strip() + " | "
#     print("-----------------")
# print(f"Final string = {str}")
#     # print(valid_segments)
#     # for seg in segments:
#     #     result_segments.append({
#     #         "id": seg.id,
#     #         "start": seg.start,
#     #         "end": seg.end,
#     #         "text": seg.text.strip()
#     #     })
#     # print(result_segments)

# # ------------------------------------------------no language no whisper parameter test start
# from silero_vad import load_silero_vad #,read_audio
# from silero_vad import get_speech_timestamps as silero_vad_get_speech_timestamps
#
# from utils import read_audio, measure_rms, whisper_model_init, peak_normalize
# import torch
# from faster_whisper import WhisperModel
# import numpy as np
# import os
# import time
#
# # load VAD model
# VAD_model = load_silero_vad()
#
# whisper_model = whisper_model_init("large-v3")
#
# # get 3s wav file vad timestep
# wav_folder = f"audio_data\\"
# files = os.listdir(wav_folder)
# final_str = ""
# return_sec = True
# # overlap_audio_data = []
# # overlap_ms = 0.3
# for file in files:
#     time1 = time.time()
#     print(f"=========================={file} Start ==========================")
#     wav_data = read_audio(f'{wav_folder}{file}')
#     # print(wav_data[0].shape)
#     wav = wav_data[0]
#     sampling_rate = wav_data[1]
#     speech_timestamps = silero_vad_get_speech_timestamps(
#         wav,
#         VAD_model,
#         threshold = 0.7,
#         sampling_rate=sampling_rate, # resample rate
#         return_seconds=return_sec,  # Return speech timestamps in seconds (default is samples)
#         min_silence_duration_ms=200,
#         min_speech_duration_ms=320,
#         speech_pad_ms=200,
#     )
#     print(speech_timestamps)
#     # print(wav.shape[0])
#     if len(speech_timestamps) == 0:
#         time2 = time.time()
#         print(f"Cost time: {time2 - time1}")
#         print(f"=========================={file} Finished ==========================")
#         continue
#     # languages = whisper_model.detect_language(wav.cpu().numpy())
#     # max_lang, max_prob = max(languages[2], key=lambda x: x[1])
#     # print(f"max_lang = {max_lang}, max_prob = {max_prob}")
#
#     max_lang = None
#
#     result_segments = []
#     valid_segments = []
#     min_silence_duration_s = 0.2
#
#     # merge two vad region less than 0.2s
#     print(f"speech_timestamps length: {len(speech_timestamps)}")
#     merge_speech_timestamps = []
#     for i,t in enumerate(speech_timestamps):
#         if len(merge_speech_timestamps) == 0:
#             merge_speech_timestamps.append({'start': t['start'], 'end': t['end']})
#         else:
#             if t['start'] - merge_speech_timestamps[-1]['end'] < min_silence_duration_s:
#                 merge_speech_timestamps[-1]['end'] = t['end']
#             else:
#                 merge_speech_timestamps.append({'start': t['start'], 'end': t['end']})
#     print(merge_speech_timestamps)
#     for i,t in enumerate(merge_speech_timestamps):
#         if return_sec:
#             start_idx = int(max(0, t['start'] * sampling_rate))
#             end_idx = int(min(wav.shape[0], t['end'] * sampling_rate))
#         else:
#             start_idx = t['start']
#             end_idx = t['end']
#         seg_dB = measure_rms(wav[start_idx:end_idx].cpu().numpy())
#         print(f"Region{i} seg_dB = {seg_dB}")
#         if seg_dB > -33:
#             # print(f"Region{i} seg_dB = {seg_dB}")
#             audio_data = peak_normalize(wav[start_idx:end_idx])
#             segments, info = whisper_model.transcribe(
#                     audio_data.cpu().numpy(),
#                     # beam_size=5,
#                     task="transcribe",  # "transcribe" or "translate"
#                     language=max_lang,
#                     # no_speech_threshold=0.4,
#                     # log_prob_threshold=-0.7,
#                     # hallucination_silence_threshold=0.5,
#                     # temperature=0.0,
#                 )
#             for seg in segments:
#                 print(f"whisper output txt = {seg.text.strip()}")
#                 final_str += seg.text.strip() + " | "
#     time2 = time.time()
#     print(f"Cost time: {time2-time1}")
#     print(f"=========================={file} Finished ==========================")
# print(f"Final string = {final_str}")
#
# # ------------------------------------------------no language no whisper parameter test end


# # ------------------------------------------------no language test start
# from silero_vad import load_silero_vad #,read_audio
# from silero_vad import get_speech_timestamps as silero_vad_get_speech_timestamps
#
# from utils import read_audio, measure_rms, whisper_model_init, peak_normalize
# import torch
# from faster_whisper import WhisperModel
# import numpy as np
# import os
# import time
#
# # load VAD model
# VAD_model = load_silero_vad()
#
# whisper_model = whisper_model_init("large-v3")
#
# # get 3s wav file vad timestep
# wav_folder = f"audio_data\\"
# files = os.listdir(wav_folder)
# final_str = ""
# return_sec = True
# # overlap_audio_data = []
# # overlap_ms = 0.3
# for file in files:
#     time1 = time.time()
#     print(f"=========================={file} Start ==========================")
#     wav_data = read_audio(f'{wav_folder}{file}')
#     # print(wav_data[0].shape)
#     wav = wav_data[0]
#     sampling_rate = wav_data[1]
#     speech_timestamps = silero_vad_get_speech_timestamps(
#         wav,
#         VAD_model,
#         threshold = 0.7,
#         sampling_rate=sampling_rate, # resample rate
#         return_seconds=return_sec,  # Return speech timestamps in seconds (default is samples)
#         min_silence_duration_ms=200,
#         min_speech_duration_ms=320,
#         speech_pad_ms=200,
#     )
#     print(speech_timestamps)
#     # print(wav.shape[0])
#     if len(speech_timestamps) == 0:
#         time2 = time.time()
#         print(f"Cost time: {time2 - time1}")
#         print(f"=========================={file} Finished ==========================")
#         continue
#     # languages = whisper_model.detect_language(wav.cpu().numpy())
#     # max_lang, max_prob = max(languages[2], key=lambda x: x[1])
#     # print(f"max_lang = {max_lang}, max_prob = {max_prob}")
#
#     max_lang = None
#
#     result_segments = []
#     valid_segments = []
#     min_silence_duration_s = 0.2
#
#     # merge two vad region less than 0.2s
#     print(f"speech_timestamps length: {len(speech_timestamps)}")
#     merge_speech_timestamps = []
#     for i,t in enumerate(speech_timestamps):
#         if len(merge_speech_timestamps) == 0:
#             merge_speech_timestamps.append({'start': t['start'], 'end': t['end']})
#         else:
#             if t['start'] - merge_speech_timestamps[-1]['end'] < min_silence_duration_s:
#                 merge_speech_timestamps[-1]['end'] = t['end']
#             else:
#                 merge_speech_timestamps.append({'start': t['start'], 'end': t['end']})
#     print(merge_speech_timestamps)
#     for i,t in enumerate(merge_speech_timestamps):
#         if return_sec:
#             start_idx = int(max(0, t['start'] * sampling_rate))
#             end_idx = int(min(wav.shape[0], t['end'] * sampling_rate))
#         else:
#             start_idx = t['start']
#             end_idx = t['end']
#         seg_dB = measure_rms(wav[start_idx:end_idx].cpu().numpy())
#         print(f"Region{i} seg_dB = {seg_dB}")
#         if seg_dB > -33:
#             # print(f"Region{i} seg_dB = {seg_dB}")
#             audio_data = peak_normalize(wav[start_idx:end_idx])
#             segments, info = whisper_model.transcribe(
#                     audio_data.cpu().numpy(),
#                     beam_size=3,
#                     task="transcribe",  # "transcribe" or "translate"
#                     language=max_lang,
#                     # no_speech_threshold=0.4,
#                     log_prob_threshold=-0.7,
#                     hallucination_silence_threshold=0.5,
#                     temperature=0.0,
#                 )
#             for seg in segments:
#                 print(f"whisper output txt = {seg.text.strip()}")
#                 final_str += seg.text.strip() + " | "
#     time2 = time.time()
#     print(f"Cost time: {time2-time1}")
#     print(f"=========================={file} Finished ==========================")
# print(f"Final string = {final_str}")
#
# # ------------------------------------------------no language test end

# ------------------------------------------------v0.1 test start
from silero_vad import load_silero_vad #,read_audio
from silero_vad import get_speech_timestamps as silero_vad_get_speech_timestamps

from utils import read_audio, measure_rms, whisper_model_init, peak_normalize
import torch
from faster_whisper import WhisperModel
import numpy as np
import os
import time

# load VAD model
VAD_model = load_silero_vad()

whisper_model = whisper_model_init("large-v3")

# get 3s wav file vad timestep
wav_folder = f"audio_data\\"
files = os.listdir(wav_folder)
final_str = ""
return_sec = True
# overlap_audio_data = []
# overlap_ms = 0.3
for file in files:
    time1 = time.time()
    print(f"=========================={file} Start ==========================")
    wav_data = read_audio(f'{wav_folder}{file}')
    # print(wav_data[0].shape)
    wav = wav_data[0]
    sampling_rate = wav_data[1]
    speech_timestamps = silero_vad_get_speech_timestamps(
        wav,
        VAD_model,
        threshold = 0.7,
        sampling_rate=sampling_rate, # resample rate
        return_seconds=return_sec,  # Return speech timestamps in seconds (default is samples)
        min_silence_duration_ms=200,
        min_speech_duration_ms=320,
        speech_pad_ms=200,
    )
    print(speech_timestamps)
    # print(wav.shape[0])
    if len(speech_timestamps) == 0:
        time2 = time.time()
        print(f"Cost time: {time2 - time1}")
        print(f"=========================={file} Finished ==========================")
        continue
    languages = whisper_model.detect_language(wav.cpu().numpy())
    max_lang, max_prob = max(languages[2], key=lambda x: x[1])
    print(f"max_lang = {max_lang}, max_prob = {max_prob}")

    result_segments = []
    valid_segments = []
    min_silence_duration_s = 0.2

    if max_prob > 0.65:
        # merge two vad region less than 0.2s
        print(f"speech_timestamps length: {len(speech_timestamps)}")
        merge_speech_timestamps = []
        for i,t in enumerate(speech_timestamps):
            if len(merge_speech_timestamps) == 0:
                merge_speech_timestamps.append({'start': t['start'], 'end': t['end']})
            else:
                if t['start'] - merge_speech_timestamps[-1]['end'] < min_silence_duration_s:
                    merge_speech_timestamps[-1]['end'] = t['end']
                else:
                    merge_speech_timestamps.append({'start': t['start'], 'end': t['end']})
        print(merge_speech_timestamps)
        for i,t in enumerate(merge_speech_timestamps):
            if return_sec:
                start_idx = int(max(0, t['start'] * sampling_rate))
                end_idx = int(min(wav.shape[0], t['end'] * sampling_rate))
            else:
                start_idx = t['start']
                end_idx = t['end']
            seg_dB = measure_rms(wav[start_idx:end_idx].cpu().numpy())
            print(f"Region{i} seg_dB = {seg_dB}")
            if seg_dB > -33:
                # print(f"Region{i} seg_dB = {seg_dB}")
                audio_data = peak_normalize(wav[start_idx:end_idx])
                segments, info = whisper_model.transcribe(
                        audio_data.cpu().numpy(),
                        beam_size=1,
                        task="transcribe",  # "transcribe" or "translate"
                        language=max_lang,
                        no_speech_threshold=0.5,
                        log_prob_threshold=-0.7,
                        hallucination_silence_threshold=0.5,
                        temperature=0.0,
                    )
                for seg in segments:
                    print(f"whisper output txt = {seg.text.strip()}")
                    final_str += seg.text.strip() + " | "
    time2 = time.time()
    print(f"Cost time: {time2-time1}")
    print(f"=========================={file} Finished ==========================")
print(f"Final string = {final_str}")

# segments, info = whisper_model.transcribe(
#     f"test_data\\test_1.wav", #20251106104253.wav",
#     task="transcribe",  # "transcribe" or "translate"
#     vad_filter=True,
#     vad_parameters={
#         "threshold": 0.7,
#         "neg_threshold": 0.6,
#         "min_speech_duration_ms": 320,
#         "min_silence_duration_ms": 500
#     }
# )
# # print(list(segments))
# print(segments)
# for seg in segments:
#     print(f"({seg.start} --> {seg.end}) text = {seg.text.strip()}")

# ------------------------------------------------v0.1 test end


# ------------------------------------------------new test1 start
# from silero_vad import load_silero_vad #,read_audio
# from silero_vad import get_speech_timestamps as silero_vad_get_speech_timestamps
#
# from utils import read_audio, measure_rms, whisper_model_init
# import torch
# import os
# import time
# import torchaudio
# from collections import deque
#
# # load VAD model
# VAD_model = load_silero_vad()
# whisper_model = whisper_model_init("large-v3")
#
# chunk_len = 3.0              # 每次輸入 3 秒
# gap_threshold = 0.4          # 兩段語音間隔超過 0.4s 視為新句子
# min_utt_duration = 1.5       # 一句話最短長度
# max_utt_duration = 5.0       # 一句話最長長度
#
# audio_buffer = deque()       # 存音訊資料 (可滑動)
# buffer_duration = 30.0       # 最多保留 30 秒的音訊
# sampling_rate = 16000
#
# in_speech = False
# current_seg_start = None
# current_seg_end = None
# abs_time = 0.0               # 紀錄當前音訊總秒數
#
# # ======== 假裝這是你的音訊來源，每次給 3 秒 ========
# def stream_audio_files(folder="audio_data\\"):
#     import os
#     # files = sorted(os.listdir(folder))
#     files = os.listdir(folder)
#     for file in files:
#         if file.endswith(".wav"):
#             wav, sr = torchaudio.load(f"{folder}/{file}")
#             if sr != sampling_rate:
#                 wav = torchaudio.functional.resample(wav, sr, sampling_rate)
#             yield wav[0]
#
# # ======== 主要流程 ========
# for chunk_index, chunk_waveform in enumerate(stream_audio_files()):
#     chunk_start_time = abs_time
#     abs_time += chunk_len
#
#     # 更新音訊緩衝區（只保留最近 30 秒）
#     audio_buffer.append(chunk_waveform)
#     total_buffer_dur = len(audio_buffer) * chunk_len
#     if total_buffer_dur > buffer_duration:
#         audio_buffer.popleft()
#
#     # 跑 VAD
#     speech_timestamps = silero_vad_get_speech_timestamps(chunk_waveform, VAD_model, sampling_rate=sampling_rate, return_seconds=True)
#     print(f"chunk_index={chunk_index}, speech_timestamps={speech_timestamps}")
#     for ts in speech_timestamps:
#         abs_start = chunk_start_time + ts["start"] #/ sampling_rate
#         abs_end = chunk_start_time + ts["end"] #/ sampling_rate
#
#         if not in_speech:
#             # 開始一句新話
#             current_seg_start = abs_start
#             current_seg_end = abs_end
#             in_speech = True
#         else:
#             gap = abs_start - current_seg_end
#             if gap <= gap_threshold:
#                 # 延伸當前句子
#                 current_seg_end = max(current_seg_end, abs_end)
#             else:
#                 # 前一句結束，判斷是否夠長送轉錄
#                 utt_dur = current_seg_end - current_seg_start
#                 if utt_dur >= min_utt_duration:
#                     start_sample = int((current_seg_start - (abs_time - total_buffer_dur)) * sampling_rate)
#                     end_sample = int((current_seg_end - (abs_time - total_buffer_dur)) * sampling_rate)
#                     full_audio = torch.cat(list(audio_buffer))
#                     utt_audio = full_audio[start_sample:end_sample]
#
#                     print(f"[轉錄] 一句話 {utt_dur:.2f}s")
#                     segments, info = whisper_model.transcribe(utt_audio.cpu().numpy(), language="zh")
#                     print("→", "".join([seg.text for seg in segments]))
#
#                 # 開新一句
#                 current_seg_start = abs_start
#                 current_seg_end = abs_end
#
#         # 如果太長就強制送出
#         if in_speech and (current_seg_end - current_seg_start) >= max_utt_duration:
#             start_sample = int((current_seg_start - (abs_time - total_buffer_dur)) * sampling_rate)
#             end_sample = int((current_seg_end - (abs_time - total_buffer_dur)) * sampling_rate)
#             full_audio = torch.cat(list(audio_buffer))
#             utt_audio = full_audio[start_sample:end_sample]
#
#             print(f"[強制轉錄] 超過 {max_utt_duration}s")
#             segments, info = whisper_model.transcribe(utt_audio.cpu().numpy(), language="zh")
#             print("→", "".join([seg.text for seg in segments]))
#
#             in_speech = False
#             current_seg_start = None
#             current_seg_end = None
#
#     # 判斷句子是否結束（chunk 結尾後無語音超過 gap_threshold）
#     if in_speech and (abs_time - current_seg_end) >= gap_threshold:
#         utt_dur = current_seg_end - current_seg_start
#         if utt_dur >= min_utt_duration:
#             start_sample = int((current_seg_start - (abs_time - total_buffer_dur)) * sampling_rate)
#             end_sample = int((current_seg_end - (abs_time - total_buffer_dur)) * sampling_rate)
#             full_audio = torch.cat(list(audio_buffer))
#             utt_audio = full_audio[start_sample:end_sample]
#
#             print(f"[句尾轉錄] {utt_dur:.2f}s")
#             segments, info = whisper_model.transcribe(utt_audio.cpu().numpy(), language="zh")
#             print("→", "".join([seg.text for seg in segments]))
#
#         in_speech = False
#         current_seg_start = None
#         current_seg_end = None
#
#     # 模擬即時延遲
#     time.sleep(0.5)
# ------------------------------------------------new test1 end