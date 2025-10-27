from pathlib import Path

ROOT = Path(__file__).parent

DATA_PAATH = ROOT / "data/merged_data.json"
GLOVE_PATH = ROOT / "mlruns/GloVe/glove.6B.100d.txt"
VOCAB_PATH =    ROOT / "mlruns/vocab/vocab.json"

MODEL_SAVE_PATH = ROOT / "mlruns/"
