import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import ffmpeg

# === 配置参数 ===
audio_path = 'the spectre.mp3'     # 输入音频文件
temp_video = 'temp_video.mp4'      # 临时视频文件
final_output = 'the spectre.mp4'  # 最终输出视频
fps = 30                           # 视频帧率

# === 加载音频 ===
y, sr = librosa.load(audio_path, sr=None)
duration = librosa.get_duration(y=y, sr=sr)
samples_per_frame = int(sr / fps)
total_frames = int(len(y) / samples_per_frame)

# === 设置图像 ===
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

X = np.linspace(0, 1, samples_per_frame)
Y = np.linspace(0, 1, 64)
X, Y = np.meshgrid(X, Y)
Z = np.zeros_like(X)

surf = [ax.plot_surface(X, Y, Z, cmap='viridis')]

def update_surface(frame):
    ax.clear()
    start = frame * samples_per_frame
    end = min(len(y), start + samples_per_frame * 64)
    segment = y[start:end]

    if len(segment) < samples_per_frame * 64:
        segment = np.pad(segment, (0, samples_per_frame * 64 - len(segment)))

    segment = segment.reshape((64, samples_per_frame))
    Z = segment
    ax.set_zlim(-1, 1)
    ax.set_axis_off()
    surf[0] = ax.plot_surface(X, Y, Z, cmap='viridis')

ani = animation.FuncAnimation(fig, update_surface, frames=total_frames, interval=1000/fps)

# === 保存动画为视频 ===
ani.save(temp_video, fps=fps, extra_args=['-vcodec', 'libx264'])

# === 添加音频到视频中 ===
input_video = ffmpeg.input(temp_video)
input_audio = ffmpeg.input(audio_path)
ffmpeg.output(input_video, input_audio, final_output, vcodec='copy', acodec='aac', strict='experimental').run()

# 清理
os.remove(temp_video)

print(f'✅ 视频生成成功: {final_output}')
