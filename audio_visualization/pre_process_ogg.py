import os
import soundfile as sf
import numpy as np
from pydub import AudioSegment

def convert_ogg_to_wav(ogg_file, wav_file):
    # Load the OGG file
    audio = AudioSegment.from_ogg(ogg_file)
    # Export as WAV
    audio.export(wav_file, format="wav")

def process_audio_files(input_folder, output_folder):
    # Create output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Iterate over all files in the input folder
    for filename in os.listdir(input_folder):
        # Check if the file is an OGG file
        # if filename.endswith(".ogg"):
        if filename.endswith(".opus"):
            # Construct full file paths
            ogg_file = os.path.join(input_folder, filename)
            wav_file = os.path.join(output_folder, filename.replace(".opus", ".wav"))

            # Convert OGG to WAV
            convert_ogg_to_wav(ogg_file, wav_file)

            # Load the WAV file
            data, samplerate = sf.read(wav_file)
            duration = len(data) / samplerate

            # Check if the duration is between 3 and 17 seconds
            if 3 <= duration <= 17:
                # Keep the file
                print(f"Kept {wav_file} (duration: {duration:.2f}s)")
            else:
                # Delete the file
                os.remove(wav_file)
                print(f"Deleted {wav_file} (duration: {duration:.2f}s)")
            os.remove(ogg_file)

# Example usage
input_folder = "meguru"
output_folder = "meguru"
process_audio_files(input_folder, output_folder)