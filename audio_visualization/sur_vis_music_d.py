"""
3D音频可视化完整代码（最终稳定版）
版本：4.1.1
环境要求：Python 3.9 + librosa 0.9.2 + scipy 1.8.1
功能：节奏同步 + 响度感知 + 动态冲击 + 冷色光效
"""

# === 环境配置 ===
import matplotlib
matplotlib.use('Agg')  # 禁用GUI后端
import cv2
import numpy as np
import librosa
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from moviepy.editor import VideoClip, AudioFileClip
import time
import traceback
import os
import psutil

# === 用户配置区（参数说明） ===
class Config:
    # 【输入输出】
    AUDIO_PATH = "Aankhei.mp3"       # 输入音频路径(WAV/MP3)
    OUTPUT_VIDEO = "Aankhei.mp4"  # 输出视频路径
    
    # 【核心参数】
    FRAME_RATE = 30                # 帧率(24/30/60)，值越大越流畅
    WIDTH, HEIGHT = 1280, 720      # 分辨率(建议16:9比例)
    DURATION = None # 处理时长(s)，None=完整时长
    
    # 【音频分析】
    BASS_RANGE = (20, 200)         # 低频响应范围(Hz)
    BEAT_SENSITIVITY = 0.85        # 节拍检测灵敏度(0.7-1.0)
    LOUDNESS_WINDOW = 0.15         # 实时响度分析窗口(s)
    
    # 【视觉参数】
    BASE_AMPLITUDE = 0.8           # 基础波形幅度(0.5-2.0)
    IMPACT_DECAY = 0.90            # 冲击衰减速度(0.85-0.98)
    LOUDNESS_WEIGHT = 0.7          # 响度影响权重(0.0=仅节拍，1.0=仅响度)
    COLOR_CHANGE_RATE = 2.5        # 颜色变化速率(0.5-3.0)
    
    # 【高级设置】
    DYNAMIC_COMPRESSION = 0.3      # 动态压缩(0.0=无压缩，1.0=最大压缩)
    PEAK_BOOST = 2.8               # 峰值增强(1.0-3.0)
    MIN_DB = -40                   # 最小响度阈值(dB)
    
    # 【系统设置】
    DPI = 100                      # 渲染精度(勿修改)
    MEMORY_LIMIT = 16              # 内存限制(GB)
    LOG_INTERVAL = 15              # 进度日志间隔(s)

# === 核心可视化系统 ===
class AudioVisualizer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.process = psutil.Process(os.getpid())
        self._verify_system()
        self._init_scene()
        self._load_audio()
        self._analyze_audio()
        self._load_audio_clip()
        
        # 状态变量
        self.current_impact = 0.0
        self.last_beat_time = 0.0
        self.phase = 0

    def _verify_system(self):
        """系统资源验证"""
        mem = psutil.virtual_memory()
        if mem.total < self.cfg.MEMORY_LIMIT * 1024**3:
            raise MemoryError(f"需要至少{self.cfg.MEMORY_LIMIT}GB内存")
        print("√ 系统资源验证通过")

    def _init_scene(self):
        """初始化3D场景"""
        plt.style.use('dark_background')
        self.fig = plt.figure(
            figsize=(self.cfg.WIDTH/self.cfg.DPI, 
                    self.cfg.HEIGHT/self.cfg.DPI),
            dpi=self.cfg.DPI,
            facecolor='black'
        )
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.ax.set_axis_off()
        plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0, hspace=0)
        
        # 生成基础波形
        x = np.linspace(-3, 3, 50)
        y = np.linspace(-3, 3, 50)
        self.X, self.Y = np.meshgrid(x, y)
        self.Z_base = 0.6 * (np.sin(1.5*self.X) + np.cos(1.5*self.Y))
        self.cmap = plt.get_cmap('cool')
        print("√ 3D场景初始化完成")

    def _load_audio(self):
        """加载音频文件"""
        print("⌛ 加载音频文件中...")
        try:
            self.y, self.sr = librosa.load(
                self.cfg.AUDIO_PATH,
                sr=None,
                mono=True,
                duration=self.cfg.DURATION
            )
            self.total_duration = librosa.get_duration(y=self.y, sr=self.sr)
            print(f"√ 音频加载成功：{self.total_duration:.1f}秒")
        except Exception as e:
            print(f"× 音频加载失败：{str(e)}")
            exit(1)

    def _analyze_audio(self):
        """音频特征分析"""
        print("⌛ 分析音频特征...")
        
        # 节拍检测
        self.tempo, self.beat_frames = librosa.beat.beat_track(
            y=self.y, sr=self.sr,
            tightness=self.cfg.BEAT_SENSITIVITY
        )
        self.beat_times = librosa.frames_to_time(self.beat_frames, sr=self.sr)
        # print(f"√ 检测到节奏：{self.tempo:.1f}BPM，节拍数：{len(self.beat_times)}")
        
        # 全谱分析
        self.spectrogram = librosa.amplitude_to_db(
            np.abs(librosa.stft(self.y)),
            ref=np.max
        )
        self.freqs = librosa.fft_frequencies(sr=self.sr)
        self.times = librosa.times_like(self.spectrogram, sr=self.sr)
        print("√ 频谱分析完成")

    def _load_audio_clip(self):
        """加载音频剪辑"""
        try:
            self.audio_clip = AudioFileClip(self.cfg.AUDIO_PATH).subclip(0, self.total_duration)
            print(f"√ 音频剪辑加载成功：{self.audio_clip.duration:.1f}秒")
        except Exception as e:
            print(f"× 音频剪辑加载失败：{str(e)}")
            exit(1)

    def _compute_impact(self, t):
        """计算综合冲击量"""
        # 节拍检测
        time_diff = np.abs(self.beat_times - t)
        nearest_beat = np.argmin(time_diff)
        beat_energy = 0.0
        
        if time_diff[nearest_beat] < 0.05:  # 50ms节拍窗口
            beat_energy = 1.0
            self.last_beat_time = t
            self.phase = (self.phase + 1) % 4
        
        # 实时响度计算
        window_start = np.searchsorted(self.times, max(0, t - self.cfg.LOUDNESS_WINDOW))
        window_end = np.searchsorted(self.times, t)
        window_db = self.spectrogram[:, window_start:window_end]
        
        # 低频能量计算
        freq_mask = (self.freqs >= self.cfg.BASS_RANGE[0]) & (self.freqs < self.cfg.BASS_RANGE[1])
        window_db_selected = window_db[freq_mask, :]
        
        # 处理空窗口情况
        if window_db_selected.size == 0:
            bass_db = self.cfg.MIN_DB
        else:
            bass_db = np.mean(window_db_selected)
        
        loudness = np.clip((bass_db - self.cfg.MIN_DB) / (-self.cfg.MIN_DB), 0, 1)
        loudness = loudness ** self.cfg.DYNAMIC_COMPRESSION
        
        # 混合节拍与响度
        impact = (
            beat_energy * (1 - self.cfg.LOUDNESS_WEIGHT) +
            loudness * self.cfg.PEAK_BOOST * self.cfg.LOUDNESS_WEIGHT
        )
        
        # 冲击衰减
        self.current_impact = max(impact, self.current_impact * self.cfg.IMPACT_DECAY)
        return self.current_impact

    def _render_frame(self, t):
        """渲染单帧"""
        try:
            # 计算冲击量
            impact = self._compute_impact(t)
            
            # 生成动态曲面
            phase = (t - self.last_beat_time) * self.tempo / 60
            Z = self.Z_base * self.cfg.BASE_AMPLITUDE
            Z += impact * np.exp(-(self.X**2 + self.Y**2)) * 1.5
            
            # 颜色映射（修复形状问题）
            color_phase = impact * self.cfg.COLOR_CHANGE_RATE
            color_values = 0.5 + 0.5 * np.sin(np.full_like(self.X, color_phase))  # 扩展为网格形状
            colors = self.cmap(color_values)  # 现在形状为(50,50,4)
            
            # 绘制曲面
            self.ax.clear()
            self.ax.set_axis_off()
            self.ax.plot_surface(
                self.X, self.Y, Z,
                facecolors=colors,
                rstride=1,
                cstride=1,
                linewidth=0,
                antialiased=False,
                shade=False
            )
            
            # 动态视角
            self.ax.view_init(
                elev=30 + 10*np.sin(t*0.2),
                azim=t*30 + 90*self.phase
            )
            self.ax.set_zlim(-2, 2)
            
            # 渲染图像
            self.fig.canvas.draw()
            buffer = self.fig.canvas.buffer_rgba()
            actual_h, actual_w = self.fig.canvas.get_width_height()
            frame = np.frombuffer(buffer, dtype=np.uint8).reshape((actual_h, actual_w, 4))[..., :3]
            
            # 添加光效
            return self._apply_glow(frame)
            
        except Exception as e:
            print(f"⚠️ 渲染失败 @ {t:.2f}s：{str(e)}")
            traceback.print_exc()
            return np.zeros((self.cfg.HEIGHT, self.cfg.WIDTH, 3), dtype=np.uint8)

    def _apply_glow(self, frame):
        """应用冷色光晕"""
        blurred = cv2.GaussianBlur(frame, (9,9), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_RGB2HSV)
        hsv[..., 0] = np.clip(hsv[..., 0]*0.9, 90, 120)  # 冷色调
        hsv[..., 1] = np.clip(hsv[..., 1]*1.3, 0, 255)   # 增强饱和度
        glow = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        return cv2.addWeighted(frame, 0.7, glow, 0.3, 0)

    def generate_video(self):
        """生成视频"""
        print("\n🚀 开始生成视频...")
        start_time = time.time()
        last_log = start_time
        
        def _progress_log(t):
            nonlocal last_log
            if time.time() - last_log > self.cfg.LOG_INTERVAL:
                elapsed = time.time() - start_time
                progress = t / self.total_duration
                remaining = (self.total_duration - t) / (progress / elapsed) if progress > 0 else 0
                print(
                    f"▏进度：{progress*100:5.1f}% | "
                    f"用时：{elapsed:5.0f}s | "
                    f"剩余：{remaining:5.0f}s | "
                    f"内存：{self.process.memory_info().rss/1024**2:.1f}MB"
                )
                last_log = time.time()

        video = VideoClip(
            make_frame=lambda t: (_progress_log(t), self._render_frame(t))[1],
            duration=self.total_duration
        )
        video = video.set_audio(self.audio_clip)
        
        try:
            video.write_videofile(
                self.cfg.OUTPUT_VIDEO,
                fps=self.cfg.FRAME_RATE,
                threads=6,
                preset='fast',
                ffmpeg_params=[
                    '-s', f'{self.cfg.WIDTH}x{self.cfg.HEIGHT}',
                    '-crf', '20',
                    '-profile:v', 'main'
                ],
                audio_bitrate='192k',
                verbose=False
            )
            print(f"\n✅ 视频生成成功：{os.path.abspath(self.cfg.OUTPUT_VIDEO)}")
        except Exception as e:
            print(f"\n× 生成失败：{str(e)}")
            exit(1)
        finally:
            plt.close()

if __name__ == "__main__":
    print("="*50)
    print("3D音频可视化系统 v4.1.1")
    print("="*50)
    visualizer = AudioVisualizer(Config)
    visualizer.generate_video()