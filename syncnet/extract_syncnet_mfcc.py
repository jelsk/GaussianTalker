#!/usr/bin/env python3
"""
SyncNet용 MFCC 오디오 feature 추출 스크립트.

syncnet_python/SyncNetInstance.py 의 evaluate() 함수 안에 있는
MFCC 추출 로직을 그대로 가져온 것 (로직 변경 없음):

    mfcc = zip(*python_speech_features.mfcc(audio, sample_rate))
    mfcc = numpy.stack([numpy.array(i) for i in mfcc])
    cc = numpy.expand_dims(numpy.expand_dims(mfcc, axis=0), axis=0)

사용법:
    python syncnet/extract_syncnet_mfcc.py --wav data/obama/aud.wav --out syncnet/obama_mfcc.npy
"""

import argparse
import numpy
import python_speech_features
from scipy.io import wavfile

parser = argparse.ArgumentParser(description="Extract SyncNet-style MFCC features from a wav file")
parser.add_argument('--wav', type=str, required=True, help='Input wav file path')
parser.add_argument('--out', type=str, required=True, help='Output .npy path')
opt = parser.parse_args()

sample_rate, audio = wavfile.read(opt.wav)

# ===== 아래는 SyncNetInstance.py의 로직을 그대로 사용 =====
mfcc = zip(*python_speech_features.mfcc(audio, sample_rate))
mfcc = numpy.stack([numpy.array(i) for i in mfcc])
cc = numpy.expand_dims(numpy.expand_dims(mfcc, axis=0), axis=0)
# ===========================================================

print(f"[INFO] sample_rate: {sample_rate}")
print(f"[INFO] mfcc shape (T,13) transposed -> (13,T): {mfcc.shape}")
print(f"[INFO] final cc shape (1,1,13,T): {cc.shape}")

numpy.save(opt.out, cc)
print(f"[INFO] saved to {opt.out}")
