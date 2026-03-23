from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_PATH = Path(f'{BASE_DIR}/datasets/AmesHousing.csv')
MODEL_PATH = Path(f'{BASE_DIR}/models/final_model.pkl')