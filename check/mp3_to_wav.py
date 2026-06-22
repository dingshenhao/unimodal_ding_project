import os
from pathlib import Path
from pydub import AudioSegment

# 设置文件夹路径
ROOT = Path(__file__).resolve().parents[1]
folder_path = str(ROOT / "1")

# 获取文件夹中所有的 MP3 文件
mp3_files = [f for f in os.listdir(folder_path) if f.endswith(".mp3")]

# 遍历所有 MP3 文件并转换为 WAV 格式
for mp3_file in mp3_files:
    mp3_path = os.path.join(folder_path, mp3_file)
    wav_file = mp3_file.replace(".mp3", ".wav")
    wav_path = os.path.join(folder_path, wav_file)

    # 加载 MP3 文件
    sound = AudioSegment.from_mp3(mp3_path)

    # 导出为 WAV 格式
    sound.export(wav_path, format="wav")

    print(f"Converted {mp3_file} to {wav_file}")
