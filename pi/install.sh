#!/usr/bin/env bash
# Install the Nafas models on a Raspberry Pi (64-bit Raspberry Pi OS).
#   curl -sSL https://raw.githubusercontent.com/Moslemjaw/Nafas/main/pi/install.sh | bash
set -euo pipefail

DIR="${NAFAS_DIR:-$HOME/nafas}"
REPO="https://github.com/Moslemjaw/Nafas.git"

if [ "$(uname -m)" != "aarch64" ] && [ "$(uname -m)" != "x86_64" ]; then
  echo "Needs 64-bit Raspberry Pi OS (this is $(uname -m)). PyTorch has no 32-bit build."
  exit 1
fi

echo "1/4  system packages"
sudo apt-get update -qq
sudo apt-get install -y -qq git python3-venv python3-pip libsndfile1 libportaudio2

echo "2/4  code"
if [ -d "$DIR/.git" ]; then git -C "$DIR" pull -q; else git clone -q --depth 1 "$REPO" "$DIR"; fi

echo "3/4  Python packages (PyTorch takes a few minutes)"
python3 -m venv "$DIR/.venv"
"$DIR/.venv/bin/pip" install -q --upgrade pip
"$DIR/.venv/bin/pip" install -q -r "$DIR/pi/requirements.txt"

echo "4/4  models"
"$DIR/.venv/bin/python" "$DIR/pi/nafas_pi.py" download
"$DIR/.venv/bin/python" "$DIR/pi/nafas_pi.py" test

cat <<EOF

Done. Nafas is in $DIR
  cd $DIR && source .venv/bin/activate
  python pi/nafas_pi.py file recording.wav   # check a recording
  python pi/nafas_pi.py mic                  # live, with a USB microphone
EOF
