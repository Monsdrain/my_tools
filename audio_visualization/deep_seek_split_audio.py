import os
import whisper
from pydub import AudioSegment
import re

def split_audio_by_sentences(input_folder, output_folder, model_name="base.en"):
    # 加载Whisper模型
    model = whisper.load_model(model_name)
    
    # 确保输出文件夹存在
    os.makedirs(output_folder, exist_ok=True)
    
    # 遍历输入文件夹中的所有wav文件
    for filename in os.listdir(input_folder):
        if not filename.lower().endswith(".wav"):
            continue
            
        input_path = os.path.join(input_folder, filename)
        output_prefix = os.path.splitext(filename)[0]
        
        try:
            # 加载音频文件
            audio = AudioSegment.from_wav(input_path)
            
            # 使用Whisper进行语音识别（带时间戳）
            result = model.transcribe(
                input_path,
                language="en",
                fp16=False  # 确保CPU兼容性
            )
            
            # 合并segments为完整句子
            sentences = []
            current_sentence = []
            for seg in result["segments"]:
                text = seg["text"].strip()
                
                # 合并当前句子
                current_sentence.append({
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": text
                })
                
                # 检测句子结束符（支持多符号判断）
                if re.search(r'[.!?…](?:\s|$)', text):
                    # 合并时间戳和文本
                    full_text = " ".join([s["text"] for s in current_sentence])
                    start_time = current_sentence[0]["start"]
                    end_time = current_sentence[-1]["end"]
                    
                    sentences.append({
                        "start": start_time,
                        "end": end_time,
                        "text": full_text
                    })
                    current_sentence = []
                    
            # 处理最后未完成的句子
            if current_sentence:
                full_text = " ".join([s["text"] for s in current_sentence])
                start_time = current_sentence[0]["start"]
                end_time = current_sentence[-1]["end"]
                sentences.append({
                    "start": start_time,
                    "end": end_time,
                    "text": full_text
                })
            
            # 切分并保存音频
            for i, sent in enumerate(sentences):
                start = int(sent["start"] * 1000)
                end = int(sent["end"] * 1000)
                
                # 确保不超过音频长度
                start = max(0, min(start, len(audio)))
                end = max(start + 100, min(end, len(audio)))  # 至少保留0.1秒
                
                chunk = audio[start:end]
                
                # 生成输出文件名
                output_filename = f"{output_prefix}_sentence_{i+1:03d}.wav"
                output_path = os.path.join(output_folder, output_filename)
                
                # 保存音频和对应文本
                chunk.export(output_path, format="wav")
                with open(output_path.replace(".wav", ".txt"), "w") as f:
                    f.write(sent["text"])
                
                print(f"Saved: {output_path} ({end-start}ms)")

        except Exception as e:
            print(f"Error processing {filename}: {str(e)}")

if __name__ == "__main__":
    input_folder = "test_voice"
    output_folder = "output"
    split_audio_by_sentences(input_folder, output_folder)