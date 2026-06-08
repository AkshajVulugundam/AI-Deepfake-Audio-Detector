**MFCC/Mel-Spectrogram Approach (Baseline)**
A lightweight deepfake audio detection model using Mel-Spectrogram + CNN, trained on the ASVspoof 2019 LA dataset as a baseline approach before moving to the transformer-based architecture.
How it works:

Audio is loaded at 16kHz and converted to a Mel-Spectrogram (128 mel bands) using librosa
Spectrograms are padded/truncated to a fixed length of 200 frames
Fed into a CNN classifier trained with Cross Entropy Loss and Adam optimizer
Trained for 5 epochs on 25,380 samples

Results:

Validation Accuracy: 99.6% on ASVspoof 2019 LA

Dataset: ASVspoof 2019 Logical Access (LA) — 25,380 audio samples (bonafide + spoof)
Tech Stack: Python · PyTorch · librosa · scikit-learn · Google Colab
