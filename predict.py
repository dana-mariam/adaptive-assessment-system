from recbole.quick_start import load_data_and_model
import torch

# تحميل المودل
config, model, dataset, train_data, valid_data, test_data = load_data_and_model(
    model_file='saved\GRU4Rec-May-02-2026_15-19-23.pth'  # حطي اسم الملف عندك بالضبط
)

model.eval()