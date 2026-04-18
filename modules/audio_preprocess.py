# modules/audio_preprocess.py
import librosa
import numpy as np
import os
from pydub import AudioSegment

INPUT_DIR = "data/audio/raw"
OUT_DIR = "data/audio/mfcc"
os.makedirs(OUT_DIR, exist_ok=True)

def convert_to_wav(in_file, out_file):
    audio = AudioSegment.from_file(in_file)
    audio = audio.set_frame_rate(16000).set_channels(1)
    audio.export(out_file, format="wav")

def extract_mfcc(wav_path, n_mfcc=40, max_len=130):
    y, sr = librosa.load(wav_path, sr=16000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    # pad or truncate
    if mfcc.shape[1] < max_len:
        pad_width = max_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0,0),(0,pad_width)), mode='constant')
    else:
        mfcc = mfcc[:, :max_len]
    return mfcc

for root, _, files in os.walk(INPUT_DIR):
    for f in files:
        if f.endswith(('.wav','.mp3','.flac')):
            raw_path = os.path.join(root, f)
            wav_path = os.path.join(root, f.split('.')[0]+'.wav')
            convert_to_wav(raw_path, wav_path)
            mfcc = extract_mfcc(wav_path)
            np.save(os.path.join(OUT_DIR, f.split('.')[0]+'.npy'), mfcc)
