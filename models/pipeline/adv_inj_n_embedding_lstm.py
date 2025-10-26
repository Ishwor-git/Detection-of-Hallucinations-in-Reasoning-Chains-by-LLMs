
#custom model functions import
from models.common import load_data, check_data_integrity
from models.injection.heuristics import generate_pure_dataset
from models.detection.lstm_with_embedding.train import main_training_loop
#universl librries import


#config import
from config import DATA_PAATH, GLOVE_PATH, MODEL_SAVE_PATH




if __name__ == "__main__":
    injection_save_path = "training_outputs/heuristics.json"
    detection_save_path = MODEL_SAVE_PATH / "lstm_emb"
    data = load_data(DATA_PAATH)
    data = check_data_integrity(data)
    injected_data = generate_pure_dataset(data, save_output=True)
    main_training_loop(data,GLOVE_PATH,detection_save_path)
    print(len(injected_data))
