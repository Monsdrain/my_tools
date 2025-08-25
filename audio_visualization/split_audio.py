import os
import whisper
from pydub import AudioSegment

# Configuration
INPUT_DIR = "chi/"  # Directory containing WAV files
OUTPUT_DIR = "output/"  # Directory to save segmented audio
MODEL_NAME = "base"  # Whisper model size: tiny, base, small, medium, large

# Create output directory if not exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load Whisper model
print(f"Loading Whisper model: {MODEL_NAME}")
model = whisper.load_model(MODEL_NAME)

# Process each WAV file in input directory
for filename in os.listdir(INPUT_DIR):
    if filename.endswith(".wav"):
        file_path = os.path.join(INPUT_DIR, filename)
        print(f"\nProcessing: {filename}")
        
        # Transcribe audio
        print("Transcribing audio...")
        result = model.transcribe(file_path, language="en")
        
        # Split audio by segments
        audio = AudioSegment.from_wav(file_path)
        for i, segment in enumerate(result["segments"]):
            start = int(segment["start"] * 1000)  # Convert to milliseconds
            end = int(segment["end"] * 1000)
            
            # Extract segment
            segment_audio = audio[start:end]
            
            # Save segmented audio
            output_path = os.path.join(
                OUTPUT_DIR,
                f"{os.path.splitext(filename)[0]}_seg{i:03d}.wav"
            )
            segment_audio.export(output_path, format="wav")
            print(f"Saved: {output_path}")

print("Processing complete!")
