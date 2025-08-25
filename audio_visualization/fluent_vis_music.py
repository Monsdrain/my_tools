import numpy as np
import librosa
import cv2
import ffmpeg
import os

# 参数设置 (Parameter Settings)
audio_path = 'spectre.mp3'  # 输入音频文件路径 (Input audio file path)
output_video_path = 'output.mp4'  # 输出视频文件路径 (Output video file path)
fps = 30  # 视频帧率 (Video frame rate)
width, height = 640, 480  # 视频分辨率 (Video resolution)
particle_count = 1000  # 粒子数量 (Number of particles)

# 检查音频文件是否存在 (Check if audio file exists)
if not os.path.exists(audio_path):
    raise FileNotFoundError(f"Audio file not found: {audio_path}")

# 读取音频文件 (Load audio file)
try:
    y, sr = librosa.load(audio_path, sr=None)
except Exception as e:
    raise ValueError(f"Error loading audio file: {e}")

# 验证音频数据类型 (Verify audio data type)
if not isinstance(y, np.ndarray):
    raise ValueError("Loaded audio is not a NumPy array. Please check the audio file.")

# 检查音频是否为空 (Check if audio is empty)
if len(y) == 0:
    raise ValueError("Audio file is empty.")

# 计算音频时长和总帧数 (Calculate duration and total frames)
duration = librosa.get_duration(y=y, sr=sr)
total_frames = int(duration * fps)

# 初始化粒子系统 (Initialize particle system)
particles = np.random.rand(particle_count, 2) * [width, height]  # 粒子位置 (Particle positions)
velocities = np.zeros((particle_count, 2))  # 粒子速度 (Particle velocities)

# 初始化视频写入器 (Initialize video writer)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video_writer = cv2.VideoWriter('temp_video.mp4', fourcc, fps, (width, height))

# 定义屏幕中心 (Define screen center)
center = np.array([width // 2, height // 2])

# 生成视频帧 (Generate video frames)
for frame in range(total_frames):
    # 计算当前时间和对应的音频片段 (Calculate current time and corresponding audio segment)
    time = frame / fps
    start_sample = int(time * sr)
    # print("8")
    # print(type(y))
    # print("88")
    # print(y)
    # print("888")
    # print(len(y),y)
    # print("8888")
    # len_y = len(y)
    end_sample = min(start_sample + int(sr / fps), len(y))
    audio_segment = y[start_sample:end_sample]
    
    # 计算音频幅度 (Calculate audio amplitude)
    amplitude = np.mean(np.abs(audio_segment)) * 50  # 放大以增强效果 (Amplify to enhance effect)
    
    # 更新粒子位置和速度 (Update particle positions and velocities)
    for i in range(particle_count):
        # 计算到中心的向量 (Calculate vector to center)
        to_center = center - particles[i]
        distance = np.linalg.norm(to_center)
        if distance > 0:
            # 归一化向量 (Normalize vector)
            direction = to_center / distance
            # 切线方向（旋转90度） (Tangent direction - rotate 90 degrees)
            tangent = np.array([-direction[1], direction[0]])
            # 根据幅度调整旋转速度 (Adjust rotation speed based on amplitude)
            rotation_speed = amplitude * 0.1
            # 更新速度 (Update velocity)
            velocities[i] = tangent * rotation_speed
            # 更新位置 (Update position)
            particles[i] += velocities[i]
            # 保持在一定半径内 (Keep within a certain radius)
            max_radius = 200 + amplitude * 100
            if distance > max_radius:
                particles[i] = center + direction * max_radius
    
    # 创建帧图像 (Create frame image)
    frame_img = np.zeros((height, width, 3), dtype=np.uint8)
    for p in particles:
        xx, yy = int(p[0]), int(p[1])
        # 根据距离调整颜色 (Adjust color based on distance)
        color_value = int(min(distance / max_radius * 255, 255))
        color = (color_value, 255, 255)  # HSV-like color effect
        cv2.circle(frame_img, (xx, yy), 2, color, -1)
    
    # 写入帧 (Write frame)
    video_writer.write(frame_img)

# 释放视频写入器 (Release video writer)
video_writer.release()

# 使用 ffmpeg 添加音频到视频 (Add audio to video using ffmpeg)
try:
    input_video = ffmpeg.input('temp_video.mp4')
    input_audio = ffmpeg.input(audio_path)
    output = ffmpeg.output(input_video, input_audio, output_video_path, vcodec='copy', acodec='aac', strict='experimental')
    ffmpeg.run(output)
except ffmpeg.Error as e:
    print(f"Error occurred while adding audio: {e.stderr.decode()}")
finally:
    # 清理临时文件 (Clean up temporary file)
    if os.path.exists('temp_video.mp4'):
        os.remove('temp_video.mp4')

print(f"Video with fluid effects generated successfully: {output_video_path}")