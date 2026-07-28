import librosa
import os
import numpy as np
import pandas as pd
data_path = "C:\\Users\\474854\\Desktop\\My projects\\My AI\\Data\\genres_original"
genres = os.listdir(data_path)
features = []
for genre in genres:
    file = os.listdir(os.path.join(data_path, genre))
    for i in range(100):
        filepath = os.path.join(data_path, genre, file[i])
        try:
            sound, sr = librosa.load(filepath, duration = 30)
            mfcc = librosa.feature.mfcc(y=sound, sr=sr, n_mfcc=13)
            mfcc_mean = np.mean(mfcc, axis = 1)
            chroma = librosa.feature.chroma_stft(y = sound, sr = sr)
            chroma_mean = np.mean(chroma, axis = 1)
            spectral_centroid = librosa.feature.spectral_centroid(y = sound, sr = sr)
            zero_crossing = librosa.feature.zero_crossing_rate(sound)
            tempo, _ = librosa.beat.beat_track(y = sound, sr = sr)#in bpm
            row = {'genre': genre,
                   'tempo': tempo,
                   'spectral_centroid':np.mean(spectral_centroid),
                   'zero_crossing_rate': np.mean(zero_crossing)}
            for x, val in enumerate(mfcc_mean):
                row[f'mfcc_{x}'] = val
            for t , val in enumerate(chroma_mean):
                row[f'chroma{t}'] = val
            features.append(row)
            print(f'Обработан: {file[i]}')
        except Exception as e:
            print(f'Ошибка с файлом {file[i]}:{e}')
df =pd.DataFrame(features)
df.to_csv('features.csv', index = False)
print(f'Готово! Обработано треков:{len(df)}')


# print(f'Частота дискретизации:{sr}', f'Длина сигнала:{len(sound)}, {len(sound)/sr:.2f}')