import librosa
import numpy as np
import matplotlib.pyplot as plt
from moviepy.editor import *
from tqdm import tqdm
import os

# 配置参数
AUDIO_PATH = "test.mp3"        # 输入音频路径
OUTPUT_VIDEO = "output.mp4"     # 输出视频路径
FRAME_RATE = 24                 # 视频帧率
WIDTH, HEIGHT = 1280, 720       # 视频分辨率
DURATION = None                 # 处理时长（None表示完整时长）

# 初始化Matplotlib
plt.style.use('dark_background')
fig = plt.figure(figsize=(WIDTH/100, HEIGHT/100), dpi=100)
ax = fig.add_subplot(111)
ax.set_xlim(0, 1)  # 时间轴范围（标准化）
ax.set_ylim(-1, 1) # 振幅范围

# 加载音频
y, sr = librosa.load(AUDIO_PATH, sr=None, duration=DURATION)
total_duration = librosa.get_duration(y=y, sr=sr)

# 生成帧生成器
def make_frame(t):
    # 清除上一帧
    ax.clear()
    
    # 计算当前时间对应的采样点
    start_sample = int(t * sr)
    end_sample = int((t + 1/FRAME_RATE) * sr)
    segment = y[start_sample:end_sample]
    
    # 如果没有数据返回黑帧
    if len(segment) == 0:
        return np.zeros((HEIGHT, WIDTH, 3))
    
    # 绘制波形
    time_axis = np.linspace(t, t + len(segment)/sr, len(segment))
    ax.plot(time_axis, segment, color='cyan', linewidth=1)
    
    # 设置动态坐标轴
    ax.set_xlim(t, t + 0.04)  # 显示最近5秒
    ax.set_ylim(-1, 1)
    ax.set_facecolor('black')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Amplitude')
    ax.set_title(f'Audio Waveform Visualization - {t:.1f}s')
    
    # 转换为图像数组
    fig.canvas.draw()
    # 兼容新版Matplotlib
    image = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    image = image.reshape(fig.canvas.get_width_height()[::-1] + (4,))  # 包含RGBA通道
    image = image[..., :3]  # 去除Alpha通道（仅保留RGB）
    image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    
    return image

# 创建视频片段
print("Generating video frames...")
video_clip = VideoClip(make_frame, duration=total_duration)
video_clip.fps = FRAME_RATE

# 添加原始音频
audio_clip = AudioFileClip(AUDIO_PATH)
video_clip = video_clip.set_audio(audio_clip)

# 输出视频文件
print("Rendering final video...")
video_clip.write_videofile(
    OUTPUT_VIDEO,
    codec='libx264',
    audio_codec='aac',
    threads=8,
    preset='slow',
    ffmpeg_params=['-crf', '18']
)

# 清理资源
plt.close()