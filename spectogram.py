import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import scipy.stats

# Variables
audio = "TapeStutter.mp3"
resolution = 11

# Load audio
y, sr = librosa.load(Path(__file__).with_name(audio), sr=None)

# STFT here
n_fft, hop_length = 8192, 64

# Convert to decibels (log scale)
S_db = librosa.amplitude_to_db(
    np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length, window="hann")),
    ref=np.max,
    top_db=120,
)

# Tempo?
onset_env = librosa.onset.onset_strength(y=y, sr=sr)
tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)
prior_lognorm = scipy.stats.lognorm(loc=np.log(120), scale=120, s=1)
dtempo_lognorm = librosa.feature.tempo(onset_envelope=onset_env, sr=sr,
                                       aggregate=None,
                                       prior=prior_lognorm)
# Average of tempo measurements
avg = 0
samples = len(dtempo_lognorm)
for i in range(samples):
    avg += i
avg = avg / samples

# Plotttt the Spectrogram
plt.figure(figsize=(resolution, resolution/2), dpi=(resolution*(resolution/2))*1.8)
librosa.display.specshow(
    S_db,
    sr=sr,
    hop_length=hop_length,
    x_axis="time",
    y_axis="log",
    cmap="turbo",  # color theme [hot, inferno, magma, turbo]
)
duration = len(y) / sr
xticks = np.arange(0, duration + 1e-9, 0.1)
plt.xticks(xticks, [f"{t:.1f}s" for t in xticks])

plt.ylim(20, 20000)
yticks = [20, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 20000]
ytick_labels = [
    f"{int(v/1000)}k" if v >= 1000 and v % 1000 == 0 else (f"{v/1000:.1f}k" if v >= 1000 else str(v))
    for v in yticks
]
plt.yticks(yticks, ytick_labels)
plt.grid(axis="y", which="both", color="white", alpha=0.25, linewidth=0.6)

plt.colorbar(format="%+2.0f dB")
plt.title(f"Freq: {audio}\nTempo: {int(avg)}")
plt.tight_layout()
plt.show()
