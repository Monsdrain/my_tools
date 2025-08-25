import matplotlib
matplotlib.use('Agg')
import librosa
import numpy as np
import matplotlib.pyplot as plt
from moviepy.editor import *

# === 安全参数配置 ===
AUDIO_PATH = "the spectre.mp3"
OUTPUT_VIDEO = "the spectre.mp4"
FRAME_RATE = 30
WIDTH, HEIGHT = 1920, 1080
MAX_DB = 20  # 最大增益限制(dB)
SAFE_ALPHA_RANGE = (0.1, 1.0)  # alpha强制范围

# === 初始化 ===
plt.style.use('dark_background')
fig = plt.figure(figsize=(WIDTH/100, HEIGHT/100), dpi=100, facecolor='black')
ax = fig.add_subplot(111)
ax.axis('off')
plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0, hspace=0)
cmap = plt.get_cmap('plasma')

# === 音频预处理 ===
y, sr = librosa.load(AUDIO_PATH, sr=None)
y = librosa.util.normalize(y) * 0.9  # 标准化防止爆音
total_duration = librosa.get_duration(y=y, sr=sr)
CHUNK_SIZE = int(sr / FRAME_RATE)

# === 安全频谱计算 ===
D = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=1024)), ref=np.max)
D = np.clip(D, -MAX_DB, None)  # 限制动态范围
D = librosa.db_to_amplitude(D)  # 转换回振幅

# === 安全帧生成 ===
def make_frame(t):
    ax.clear()
    ax.axis('off')
    
    try:
        current_frame = min(int(t * D.shape[1]/total_duration), D.shape[1]-2)
        current_D = D[:, current_frame]
        freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
        max_D = np.max(current_D) if np.max(current_D) > 0 else 1.0
        
        # === 安全频谱柱 ===
        for i in range(0, len(freqs), 10):
            freq = freqs[i]
            if freq > 20000: continue
            
            normalized_D = current_D[i] / max_D
            safe_alpha = np.clip(0.3 + normalized_D * 0.4, *SAFE_ALPHA_RANGE)
            height = np.clip(normalized_D * 0.8, 0, 1.0)
            
            ax.fill_betweenx(
                y=np.linspace(-height, height, 2),
                x1=t + i/len(freqs)*5,
                x2=t + (i+10)/len(freqs)*5,
                color=cmap(freq/20000),
                alpha=safe_alpha,
                edgecolor='none'
            )
        
        # === 安全波形 ===
        start = int(t * sr)
        end = start + CHUNK_SIZE
        segment = y[start:end] if end < len(y) else np.zeros(CHUNK_SIZE)
        segment = np.clip(segment, -1, 1)  # 限制幅值
        
        x_wave = np.linspace(t, t+5, len(segment))
        y_wave = segment * (0.8 + np.mean(current_D[:10]))  # 安全增益
        
        ax.plot(x_wave, y_wave,
               color=cmap(np.clip(np.sin(t), 0.2, 0.8)),
               lw=np.clip(0.5 + np.mean(current_D)*2, 0.5, 3.0),
               alpha=np.clip(0.5 + np.mean(current_D)*0.3, 0.2, 1.0),
               solid_capstyle='round')
    
    except Exception as e:
        print(f"安全模式 @ {t:.2f}s: {str(e)}")
        return np.zeros((HEIGHT, WIDTH, 3))
    
    fig.canvas.draw()
    return np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape((HEIGHT, WIDTH, 4))[..., :3]

# === 执行渲染 ===
if __name__ == "__main__":
    video_clip = VideoClip(make_frame, duration=total_duration).set_fps(FRAME_RATE)
    video_clip.write_videofile(OUTPUT_VIDEO, threads=6, preset='fast', ffmpeg_params=['-crf', '18'])
    plt.close()