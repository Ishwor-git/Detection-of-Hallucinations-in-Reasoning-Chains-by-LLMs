import pathlib
from models.detection.lstm.training import main_training_loop
from models.common.utils import load_data, check_data_integrity, setup_logging

from config import VOCAB_PATH, GLOVE_PATH, MODEL_SAVE_PATH

if __name__ == "__main__":
    ROOT = pathlib.Path(__file__).resolve().parent

    LOG = setup_logging(log_file=ROOT / "training_output.log")
    LOG.info("Initiating training ... ")

    # injection_save_path = MODEL_SAVE_PATH / "injected_data/heuristics.json"
    # data_path = "data/injected_data/output/merge_output.json"
    # data_path = "data/test_data/test_data.json"
    data_path = "data/injected_data/output/filtered.json"

    model_save_path = MODEL_SAVE_PATH / "lstm_emb/model.pt"
    model_save_path.parent.mkdir(parents=True, exist_ok=True)

    cache_path = ROOT / "__model__/model.pt"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    vocab_path = VOCAB_PATH / "lstm_emb.json"
    data = load_data(data_path)
    data = check_data_integrity(data)

    main_training_loop(data,vocab_path,model_save_path,cache_path, LOG, embedding_path=GLOVE_PATH, pre_trained_emb=True,embedding_dim=100, hidden_dim=128, epoch=40)
