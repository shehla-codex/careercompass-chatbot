"""Run:  python train_model.py"""

from chatbot.training import run_training

report = run_training(save=True)
for key, value in report.items():
    if key not in ("labels", "confusion_matrix"):
        print(f"{key}: {value}")
print("Saved model and report in models/")
