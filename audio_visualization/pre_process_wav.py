import os
import glob
from pydub import AudioSegment

folder_path = 'touko'
# opus_files = glob.glob(os.path.join(folder_path, '*.opus'))

# opus_files = glob.glob(os.path.join(folder_path, '*.ogg'))

opus_files = glob.glob(os.path.join(folder_path, '*.wav'))



print(opus_files)
for opus_file in opus_files:
    print(opus_file)
    try:
        # 显式指定格式为 'ogg'（解决格式识别问题）
        audio = AudioSegment.from_file(opus_file, format='wav')  # 关键修改
        duration_sec = len(audio) / 1000

        if duration_sec > 17 or duration_sec <3:
            os.remove(opus_file)
            print(f"已删除：'{opus_file}'（时长：{duration_sec}秒）")
        """
        else:
            wav_file = os.path.splitext(opus_file)[0] + '.wav'
            print(wav_file)
            audio.export(wav_file, format='wav')
            os.remove(opus_file)
            print(f"已转换：'{opus_file}' 为 '{wav_file}'，并删除原文件。")
        """
    except Exception as e:
        print(f"处理文件 '{opus_file}' 时出错：{e}")