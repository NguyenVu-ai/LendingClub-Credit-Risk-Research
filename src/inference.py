from pathlib import Path
import json
import joblib
import pandas as pd

def load_final_model(root=None):
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    model_path = root / "models/final/best_model.joblib"
    meta_path = root / "models/final/model_metadata.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Chưa có model cuối cùng. Hãy chạy python -m src.run_pipeline trước.")
    model = joblib.load(model_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return model, metadata

def predict_file(input_csv, output_csv, root=None):
    model, meta = load_final_model(root)
    df = pd.read_csv(input_csv, low_memory=False)
    df.columns = [str(c).strip().lower() for c in df.columns]
    features = meta["features"]
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"File đầu vào thiếu feature: {missing}")
    prob = model.predict_proba(df[features])[:, 1]
    threshold = float(meta["threshold"])
    result = df.copy()
    result["probability_charged_off"] = prob
    result["predicted_class"] = (prob >= threshold).astype(int)
    result["predicted_status"] = result["predicted_class"].map({0: "Fully Paid", 1: "Charged Off"})
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    return result
