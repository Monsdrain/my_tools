import matplotlib
matplotlib.use('Agg')
import librosa
import numpy as np
import matplotlib.pyplot as plt
from moviepy.editor import *

# 配置参数
AUDIO_PATH = "the spectre.mp3"
OUTPUT_VIDEO = "the spectre.mp4"
FRAME_RATE = 24
WIDTH, HEIGHT = 1280, 720
DURATION = None  # 完整时长

# 初始化纯黑背景
plt.style.use('dark_background')
fig = plt.figure(figsize=(WIDTH/100, HEIGHT/100), dpi=100, facecolor='black')
ax = fig.add_subplot(111)

# 完全隐藏所有坐标元素
ax.axis('off')
ax.set_xticks([])
ax.set_yticks([])
ax.set_xticklabels([])
ax.set_yticklabels([])

# 去除所有边距
plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0, hspace=0)

# 加载音频
y, sr = librosa.load(AUDIO_PATH, sr=None, duration=DURATION)
total_duration = librosa.get_duration(y=y, sr=sr)

# 生成帧函数
def make_frame(t):
    ax.clear()
    ax.axis('off')  # 每次清除后需要重新隐藏坐标轴
    
    # 获取当前音频段
    start_sample = int(t * sr)
    end_sample = int((t + 1/FRAME_RATE) * sr)
    segment = y[start_sample:end_sample]
    
    if len(segment) > 0:
        # 绘制纯波形（调整线宽和颜色）
        ax.plot(np.linspace(0, 1, len(segment)), 
                segment, 
                color='cyan',
                linewidth=0.5,
                alpha=0.8)
    
    # 转换为图像数据
    fig.canvas.draw()
    image = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    image = image.reshape((HEIGHT, WIDTH, 4))
    return image[..., :3]  # 移除Alpha通道

# 创建视频
video_clip = VideoClip(make_frame, duration=total_duration)
video_clip.fps = FRAME_RATE

# 添加音频
audio_clip = AudioFileClip(AUDIO_PATH)
video_clip = video_clip.set_audio(audio_clip)

# 输出视频
video_clip.write_videofile(
    OUTPUT_VIDEO,
    codec='libx264',
    audio_codec='aac',
    threads=4,
    preset='fast',
    ffmpeg_params=['-crf', '22']
)

plt.close()