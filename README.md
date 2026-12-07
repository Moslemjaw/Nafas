# Nafas

Nafas (نَفَس, "breath") is our capstone project at Abdullah Al-Salem University. The
idea is a smart vest that keeps track of the breathing of people with asthma at home.
It has microphones for coughs and for the lungs, and all the analysis happens on a
Raspberry Pi inside the system, so no audio has to go to a server.

This repo is the AI side of the project and a phone prototype we built to test it
before the vest hardware is ready. So far we have:

- a cough detector (small CNN) that listens to 1-second windows and says cough / not cough
- a lung sound model (ResNet18) that listens to one breath and says normal, crackles,
  wheeze or both
- a web app that runs both models on a phone, with a guided lung check and a live view
  on a computer screen

Nafas does not diagnose anything. It flags warning signs and the decision stays with
a doctor.

Try the app: https://nafas-lemon.vercel.app (computer screen view: add `#display` to
the link). Backup copy: https://moslemjaw.github.io/Nafas/

## Team

Capstone Group 5:

- Moslem Jawich
- Rayan Alsousou

Supervisors: Dr. Khaled Alanezi and Dr. Abdullah Karar

## Where we are now

Our main source is `Nafas_training_Notebook.ipynb`. It trains and tests both models and
saves them as `.pkl` files in `pickles/`, which is what the Raspberry Pi will load.
These are the numbers in our SRS, report and slides:

| Model | Trained on | Tested on | Result | Size |
|---|---|---|---|---|
| Cough detector | COUGHVID, Coswara, ESC-50 (449,617 clips) | 66,324 clips from people the model never saw | F1 0.954 (precision 0.957, recall 0.950, specificity 0.987), threshold 0.81 | 294k params, 1.2 MB |
| Lung sounds | ICBHI 2017 (6,781 breaths) | official test split, 2,756 breaths from 49 patients | ICBHI score 0.533 (Se 0.337, Sp 0.728) | 11.2M params, 44.8 MB |

Both models learned from other people's phones and stethoscopes, not from our vest
mics, so we still need to record our own data and fine-tune on it.

## Run the models on a Raspberry Pi

You need a Raspberry Pi 4 or 5 with **64-bit** Raspberry Pi OS (PyTorch has no 32-bit
version) and internet.

**1. Install (one command, about 10 minutes):**

```bash
curl -sSL https://raw.githubusercontent.com/Moslemjaw/Nafas/main/pi/install.sh | bash
```

This:
- downloads the code to `~/nafas`
- installs Python, PyTorch and librosa
- downloads both models (the lung model comes from [Release v1.0](https://github.com/Moslemjaw/Nafas/releases/tag/v1.0))
- checks each model file's SHA-256
- runs a self-test

**2. Use it from the terminal:**

```bash
cd ~/nafas && source .venv/bin/activate
python pi/nafas_pi.py test                 # load both models and check them
python pi/nafas_pi.py file recording.wav   # coughs and lung sounds in a recording
python pi/nafas_pi.py mic                  # live, with a USB microphone (Ctrl + C to stop)
```

**3. Or connect the models to your own code:**

```python
import sys; sys.path.insert(0, "pi")
from nafas_pi import Nafas

nf = Nafas()                                # loads and checks both .pkl models

# audio: 16 kHz mono float32 numpy arrays
p = nf.cough_prob(one_second)               # probability of a cough
is_cough = p >= nf.cough["threshold"]       # threshold 0.81

label, probs = nf.lung_class(nf.lung_feats(four_seconds))
# label is one of: normal, crackle, wheeze, both
```

If a model file has been changed, its SHA-256 won't match, and the Pi refuses to load
it. More details are in [pi/README.md](pi/README.md).

The ESP32 → Pi socket link isn't built yet. For now the Pi runs the models on
recordings or a USB microphone. When the vest is ready, its audio frames will go into
the same `cough_prob` and `lung_class` functions.

## Datasets

All the datasets are public and already labelled. They are too big for GitHub (tens of
GB together), so they are not in the repo. [SETUP.md](SETUP.md) has the download links
and the steps to set everything up on another computer.

| Dataset | What it is | What we used it for | How much we used |
|---|---|---|---|
| [COUGHVID](https://zenodo.org/records/7024894) v3 | ~34,000 phone recordings of coughs | coughs (only recordings scored ≥ 0.8 as a cough) | 80,835 cough clips |
| [Coswara](https://github.com/iiscleap/Coswara-Data) | 2,747 people recording coughs, breathing, counting and vowels | coughs, plus breathing and speech as "not cough" | 25,437 cough + 327,682 not-cough clips |
| [ESC-50](https://github.com/karolpiczak/ESC-50) | 2,000 clips of everyday sounds in 50 classes | the coughing class as cough, the rest as not cough | 102 cough + 15,561 not-cough clips |
| [ICBHI 2017](https://bhichallenge.med.auth.gr/) | 920 stethoscope recordings from 126 patients, every breath labelled by doctors | lung sounds | 6,781 breaths |

We haven't used HF_Lung yet, and we haven't recorded anything with the vest yet. The
vest recordings are the most important missing piece.

## Files

| File | What it does |
|---|---|
| `cough_prep.py` | cuts the cough datasets into labelled 1 s clips |
| `train.py` | cough model: features, training, testing, ONNX export, copy to the app |
| `lung_prep.py` | cuts the ICBHI recordings into labelled breaths |
| `train_lung.py` | lung model: same steps, with a choice of small CNN or ResNet18 |
| `Nafas_training_Notebook.ipynb` | our main notebook: trains and tests both models and saves them as `.pkl` files |
| `pickles/` | the saved `.pkl` models and results (the lung model is on the Releases page) |
| `pi/` | runs both models on the Raspberry Pi: `install.sh` (one-command setup) and `nafas_pi.py` |
| `web/` | the phone app (React + Vite + TypeScript), see [web/README.md](web/README.md) |
| `.github/workflows/pages.yml` | builds the app and puts it on GitHub Pages |

Not in git: the datasets, the clips and features the scripts make (`cough_dataset/`,
`lung_dataset/`), our ICBHI test sounds (`test_sounds/`) and our data workbook
(`Nafas_Data.xlsx`, it has patient-level ICBHI data).

## Cough model

Steps (full commands and timings are in SETUP.md):

```bash
python cough_prep.py --coughvid coughvid --coswara Coswara-Data/Extracted_data --esc50 ESC-50 --out cough_dataset
python train.py features --data cough_dataset
python train.py train --data cough_dataset --epochs 25 --noise 0.5
python train.py web --data cough_dataset
```

### Making the clips

Everything is converted to 16 kHz mono. For cough recordings we find the loud parts
with `librosa.effects.split` (30 dB below the peak, at least 100 ms) and take a 1 s clip
around each one. For everything else we slide a 1 s window with a 0.5 s step and skip
the silent parts.

We split the data 70/15/15 by person (or by recording for ESC-50), so nobody appears
in both training and testing. Otherwise the test score would partly measure how well
the model remembers voices. We have 449,617 clips, about 3.2 not-cough clips for every
cough:

| Split | cough | not cough |
|---|---|---|
| train | 74,369 | 238,536 |
| val | 16,102 | 54,286 |
| test | 15,903 | 50,421 |

### The model

The input is a log-mel spectrogram (25 ms window, 10 ms hop, 64 mel bands from 50 Hz
to 8 kHz), which gives a 64 × 101 image per clip. The network is 4 conv blocks
(16, 32, 64, 128 channels) with batch norm and max pooling, then global average
pooling, dropout 0.3 and one output. 293,841 parameters in total.

Training details:

- binary cross-entropy, with coughs weighted ~3.2× because there are 3.2× more
  non-cough clips
- AdamW, one-cycle learning rate (max 3e-3), batch size 256, 25 epochs
- augmentation: random gain, small time shifts, one frequency mask and one time mask
- background noise mixing: half the training clips get a random non-cough clip added
  at 0 to 20 dB SNR
- after every epoch we pick the threshold with the best F1 on val and keep the best
  epoch. The test set is only used once at the end.

### Results

On the test set (66,324 clips from people the model never saw), with the threshold
chosen on val (0.81):

| | predicted not cough | predicted cough |
|---|---|---|
| not cough | 49,750 | 671 (false alarms) |
| cough | 797 (missed) | 15,106 |

| F1 | precision | recall | specificity | accuracy | ROC AUC |
|---|---|---|---|---|---|
| 0.954 | 0.957 | 0.950 | 0.987 | 0.978 | 0.997 |

With background noise mixed into the test clips:

| Noise level | F1 | recall | precision |
|---|---|---|---|
| clean | 0.953 | 0.950 | 0.957 |
| 20 dB SNR | 0.949 | 0.946 | 0.952 |
| 10 dB SNR | 0.938 | 0.927 | 0.948 |
| 5 dB SNR | 0.923 | 0.902 | 0.945 |
| 0 dB SNR | 0.893 | 0.850 | 0.940 |

Even when the noise is as loud as the cough, it still finds 85% of coughs. In an
earlier run without noise mixing, F1 dropped to 0.665 at 0 dB, so noise mixing is
what makes it work in a real room.

By dataset:

| Dataset | test coughs | test non-coughs | coughs caught | false-alarm rate |
|---|---|---|---|---|
| Coswara | 3,746 | 48,213 | 0.925 | 0.013 |
| COUGHVID | 12,145 | 0 | 0.958 | - |
| ESC-50 | 12 | 2,208 | 1.000 | 0.013 |

The everyday sounds most often called a cough (ESC-50) were sneezing (10), laughing
(7), dog (4) and clock tick (3).

**First test on our own mic.** On a recording made with our own microphone (talking,
breathing, a few coughs), the model found all the coughs, but it also counted a knock
on the table as a cough. This matches the test results, where most false alarms come
from everyday sounds.

### Problems we still have

- Some everyday sounds (sneezing, laughing, knocks) still trigger it. We plan to add
  more negative examples (knocks, claps, doors, dropped objects) to training.
- All the training audio comes from phones. The vest mics will sound different, so we
  need a few hundred of our own recordings for fine-tuning.
- It only knows that someone coughed, not why.

### Earlier experiments

Before the notebook we tried a few rounds. Without noise mixing (round 1) F1 fell from
0.953 on clean audio to 0.665 at 0 dB. In round 3 we also cut speech and breathing
around their loud parts, which cut false alarms on loud voices by about half
(F1 0.948, threshold 0.85). The phone app in `web/` still uses that round 3 model.

### Using the trained model

`pickles/nafas_cough_model.pkl` has the network, the per-band mean and std, the
threshold and the test results. To score a 1 s, 16 kHz window `y`:

1. `x = log(melspectrogram(y, sr=16000, n_fft=400, hop_length=160, n_mels=64, fmin=50, fmax=8000) + 1e-6)`
2. `x = (x - mean) / std`
3. run it as `[1, 1, 64, 101]`; it's a cough if `sigmoid(logit) >= 0.81`

A `.pkl` file can run code when it is loaded, so on the Pi we check its SHA-256 first.

## Lung model

This one classifies each breath as normal, crackles, wheeze or both.

```bash
python lung_prep.py --icbhi ICBHI_final_database --split ICBHI_challenge_train_test.txt --out lung_dataset
python train_lung.py features --data lung_dataset
python train_lung.py train --data lung_dataset --arch resnet18 --recnorm --mixup 0.4 --epochs 30 --lr 1e-3
python train_lung.py web --data lung_dataset
```

How we set it up:

- Each breath is padded (by repeating it) or cropped to 4 s. 90% of breaths are
  shorter than 4.1 s. We also keep the chest position so we can compare left and right.
- We used the official ICBHI patient split so our test score can be compared with
  papers. Two patients (156 and 218) are on both sides of the official split, so we
  dropped their training breaths and left the test set as it is.
- The log-mel here goes from 50 Hz to 2 kHz (where lung sounds are) with a longer 64 ms
  window, because wheezes are tonal and need finer frequency detail. That gives 64 × 401.
- For each recording we subtract its average spectrum. This removes a lot of the
  stethoscope's own sound but keeps the crackles and wheezes. On the vest this would be
  a running average for each mic.
- The ICBHI score is (Se + Sp) / 2, where Sp is normal breaths called normal and Se is
  abnormal breaths given the exact right class.

Training: ResNet18 pretrained on ImageNet (the 1-channel log-mel is stretched to 128
bands and copied to 3 channels), a new head with dropout 0.3 and 4 outputs,
cross-entropy with class weights, AdamW (lr 1e-3), batch size 64, 30 epochs, mixup 0.4.
11,178,564 parameters.

| Split | patients | normal | crackle | wheeze | both |
|---|---|---|---|---|---|
| train | 61 | 1,774 | 1,028 | 390 | 203 |
| val | 16 | 279 | 158 | 96 | 97 |
| test | 49 | 1,579 | 649 | 385 | 143 |

### Results

On the official test split (2,756 breaths from 49 patients):

| ICBHI score | Se | Sp | accuracy | macro F1 | normal vs abnormal F1 |
|---|---|---|---|---|---|
| 0.533 | 0.337 | 0.728 | 0.561 | 0.383 | 0.501 |

| true \ predicted | normal | crackle | wheeze | both | recall |
|---|---|---|---|---|---|
| normal | 1,150 | 191 | 235 | 3 | 0.728 |
| crackle | 391 | 231 | 26 | 1 | 0.356 |
| wheeze | 182 | 24 | 161 | 18 | 0.418 |
| both | 67 | 19 | 52 | 5 | 0.035 |

Papers on this split get about 0.50 to 0.55 with small models, so we are in the normal
range. Many crackles and wheezes are called normal, and "both" (the rarest class) is
almost never found. Finding more abnormal breaths is the main thing to improve.

The score also depends on the random seed. Over 5 training runs it is 0.502 ± 0.024,
and averaging the 5 models gives 0.525 and finds more "both" breaths (0.147 instead of
0.035). So differences under about 0.02 between two single runs don't mean much.

Before the ResNet18 we tried the small cough CNN: 0.440 at first, and 0.524 after adding
per-recording normalization and mixup.

### The stethoscope problem

The biggest problem we found is that in ICBHI the type of stethoscope is mixed up with
the labels:

| Stethoscope | train breaths | test breaths | Se | Sp | score |
|---|---|---|---|---|---|
| AKG C417L | 2,109 | 1,836 | 0.337 | 0.784 | 0.561 |
| Meditron | 783 (73% normal) | 459 | 0.200 | 0.914 | 0.557 |
| Littmann 3200 | 28 (mostly abnormal) | 461 (70% normal) | 0.485 | 0.388 | 0.436 |

The model hardly saw the Littmann 3200 in training, and what it saw was mostly
abnormal, so it calls many Littmann test breaths abnormal. Our vest will only have one
mic type, so this exact problem won't happen there, but it shows the model has to be
fine-tuned on vest recordings before we can trust it.

## Saved models (.pkl)

The notebook saves both models in `pickles/` (`nafas_cough_model.pkl`, and
`nafas_lung_model.pkl`, 44.8 MB, which is on the Releases page because it is too big
for this folder) plus `nafas_results.pkl` with all the test results. It also loads the
`.pkl` files back and checks they give the same answers (100% of 2,000 cough clips and
2,756 breaths). Each file has the model, the feature settings, the threshold, the test
results and how to use it.

## Phone app

The app is a React + Vite + TypeScript PWA. Both models run inside the phone's
browser with onnxruntime-web, so the audio stays on the phone. More details are in
[web/README.md](web/README.md).

- Coughs tab: counts coughs live from the mic, with a probability meter, a 30 s graph
  and a list of coughs.
- Lung check tab: a guided check at 4 spots (front and back, needs a helper) or 2 front
  spots. Each step shows a chest drawing with where to put the phone, then a breathing
  circle guides you through 6 breaths (2 s in, 2 s out, so every 4 s is one breath).
  At the end it colors each spot and tells you if left and right sound different.
- Computer screen: open the app with `#display` on a computer and scan the QR code with
  the phone. The computer then shows the cough count and the lung check live. We used
  MQTT for this demo. On the Pi, the vest will send its audio over a TLS socket
  instead (Dr. Khaled's advice). Only numbers and labels
  are sent, and they are encrypted with a key that is only inside the QR code.
- It's hosted on Vercel, with GitHub Pages as a backup. Both update when we push to
  `main`.

How we tested it (playing recordings instead of using the mic):

- the TypeScript log-mel matches the Python one (max difference 0.004), and the app gave
  the same lung labels as Python on all 24 test breaths
- on full recordings of 3 Coswara people from the test split, it counted 36 of 37
  coughs, with no false alarms on breathing, counting, sneezing, laughing or knocking.
  The one it missed was two coughs 0.65 s apart that it counted as one.
- the phone and the computer screen showed the same counts and results

## Next steps

- Record coughs and breaths with the vest mics and fine-tune both models on them.
- Connect the vest to the Pi: send audio from the 3 LM393 mics on the ESP32 over a TLS
  socket into `pi/nafas_pi.py` (the models already run on the Pi). In our design the
  ESP32 only collects the audio and the Pi does all the AI.
- Build the final patient app with React Native and Expo, and the doctor dashboard with
  React.
- Lung model: add HF_Lung and average a few training runs.
- Cough model: add more everyday sounds to reduce false alarms.
