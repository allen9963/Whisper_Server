from pydub import AudioSegment
import math
import numpy as np

def cut_audio_by_second(input_file, output_prefix, segment_duration_sec):
    """
    將音檔按指定秒數切割成多個片段。

    Args:
        input_file (str): 輸入音檔的檔案路徑。
        output_prefix (str): 輸出檔案的前綴。
        segment_duration_sec (int): 每段音檔的持續時間（秒）。
    """
    # 讀取音檔
    audio = AudioSegment.from_file(input_file)
    print(type(audio))
    duration_ms = len(audio) # 音檔總長度（毫秒）

    # 計算需要切割的次數
    num_segments = math.ceil(duration_ms / (segment_duration_sec * 1000))

    for i in range(num_segments):
        # 計算每個片段的起始和結束時間（毫秒）
        start_time = i * segment_duration_sec * 1000
        end_time = start_time + segment_duration_sec * 1000

        # 確保結尾不會超出音檔長度
        if end_time > duration_ms:
            end_time = duration_ms

        # 截取片段
        segment = audio[start_time:end_time]
        samples = np.array(segment.get_array_of_samples()).astype(np.float32)
        normalized = samples / np.max(np.abs(samples))
        segment = segment._spawn((normalized * 32767).astype(np.int16).tobytes())
        # 產生輸出檔名
        output_file = f"{output_prefix}_segment_{i+1:03d}.wav"

        # 匯出片段
        segment.export(f"audio_data_normalizer\\{output_file}", format="wav")
        print(f"已匯出: {output_file}")

# 範例用法
input_audio = "test_data\\test_1.wav" # 替換成您的音檔路徑
output_file_prefix = "test_audio"
segment_duration = 3 # 每段 3 秒

cut_audio_by_second(input_audio, output_file_prefix, segment_duration)