"""Train the voice-only model without replacing the API's voice model."""
import argparse
import os

from train import voice

HERE = os.path.dirname(__file__)
DEFAULT_DATA = os.path.abspath(os.path.join(HERE, "..", "..", "Datasets", "voice dataset"))

def main():
    parser = argparse.ArgumentParser(description="Train the M2 voice screening model.")
    parser.add_argument("--data", default=DEFAULT_DATA, help="Folder containing Voice_Dataset/")
    args = parser.parse_args()

    data = os.path.abspath(args.data)
    if not os.path.isdir(os.path.join(data, "Voice_Dataset")):
        parser.error(f"Expected Voice_Dataset/ inside data folder: {data}")

    voice(data, model_name="voice_m2")

if __name__ == "__main__":
    main()
