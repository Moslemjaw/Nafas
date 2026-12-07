# Nafas on the Raspberry Pi

Needs a Raspberry Pi 4 or 5 with **64-bit** Raspberry Pi OS and internet.

## Install (one command)

```bash
curl -sSL https://raw.githubusercontent.com/Moslemjaw/Nafas/main/pi/install.sh | bash
```

It downloads the code to `~/nafas`, installs Python and PyTorch, downloads both models,
checks each model file's SHA-256, and runs a self-test. It takes about 10 minutes.

## Use

```bash
cd ~/nafas && source .venv/bin/activate
python pi/nafas_pi.py test                 # load both models and check them
python pi/nafas_pi.py file recording.wav   # coughs and lung sounds in a recording
python pi/nafas_pi.py mic                  # live, with a USB microphone
```

## The models

| Model | File | Where it comes from |
|---|---|---|
| Cough (small CNN, F1 0.954) | `pickles/nafas_cough_model.pkl` | In this repo |
| Lung (ResNet18, ICBHI score 0.533) | `pickles/nafas_lung_model.pkl` | [Release v1.0](https://github.com/Moslemjaw/Nafas/releases/tag/v1.0) (45 MB) |

A model file that doesn't match its SHA-256 is refused, so a changed file can't run on the Pi.
