import os
import numpy as np
import librosa
import cv2
import ffmpeg

# ==== 配置参数 ====
audio_path = 'test.mp3'
temp_video = 'temp_3d_bars.mp4'
final_output = 'test.mp4'
fps = 30
width, height = 1280, 720
bar_count = 64
bar_width = width // bar_count
max_bar_height = height // 2

# ==== 加载音频 ====
y, sr = librosa.load(audio_path, sr=None)
duration = librosa.get_duration(y=y, sr=sr)
samples_per_frame = int(sr / fps)
total_frames = int(len(y) / samples_per_frame)

# ==== 初始化视频写入器 ====
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video_writer = cv2.VideoWriter(temp_video, fourcc, fps, (width, height))

# ==== 渲染每一帧 ====
for frame in range(total_frames):
    start = frame * samples_per_frame
    end = start + samples_per_frame
    audio_segment = y[start:end]
    
    if len(audio_segment) < samples_per_frame:
        audio_segment = np.pad(audio_segment, (0, samples_per_frame - len(audio_segment)))

    # 进行傅里叶变换获取频率幅度
    fft_result = np.abs(np.fft.fft(audio_segment)[:samples_per_frame // 2])
    fft_result = fft_result[:bar_count]  # 只取前bar_count个频段
    fft_result = fft_result / np.max(fft_result + 1e-6)  # 归一化
    fft_result = np.clip(fft_result, 0, 1)

    # 背景
    frame_img = np.zeros((height, width, 3), dtype=np.uint8)

    # 画立体条形图
    for i in range(bar_count):
        x = i * bar_width + bar_width // 4
        bar_h = int(fft_result[i] * max_bar_height)
        color = (int(255 * fft_result[i]), 255 - int(255 * fft_result[i]), 200)  # 彩色渐变

        # “立体感”用三条渐变条叠加模拟
        cv2.rectangle(frame_img, (x, height//2 - bar_h), (x + bar_width//2, height//2 + bar_h), color, -1)
        cv2.rectangle(frame_img, (x+4, height//2 - bar_h), (x + bar_width//2+4, height//2 + bar_h), (color[0]//2, color[1]//2, color[2]//2), -1)

    # 添加炫光模糊
    glow = cv2.GaussianBlur(frame_img, (0, 0), sigmaX=15, sigmaY=15)
    frame_img = cv2.addWeighted(glow, 0.6, frame_img, 0.4, 0)

    # 叠加中心光晕
    cv2.circle(frame_img, (width // 2, height // 2), 100, (255, 255, 255), -1)
    glow2 = cv2.GaussianBlur(frame_img, (0, 0), sigmaX=25, sigmaY=25)
    frame_img = cv2.addWeighted(glow2, 0.4, frame_img, 0.6, 0)

    video_writer.write(frame_img)

video_writer.release()

# ==== 合成音频 ====
# ffmpeg.input(temp_video).output(audio_path, final_output, vcodec='copy', acodec='aac').run()
# ==== 合成音频 ====
input_video = ffmpeg.input(temp_video)
input_audio = ffmpeg.input(audio_path)

ffmpeg.output(input_video, input_audio, final_output, vcodec='copy', acodec='aac').run()

os.remove(temp_video)

print(f"✅ 3D 音频频谱视频生成成功: {final_output}")
