from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import tempfile
import os
import json
from bias_detection_engine import run_fairness_audit, predict_new

app = FastAPI(
    title="Fairness Audit API",
    description="Detect bias and discrimination in any CSV dataset",
    version="1.0.0"
)

# Allow frontend to connect from any URL
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Route 1: Health check ──
@app.get("/")
def health_check():
    return {"status": "running", "message": "Fairness Audit API is live"}

# ── Route 2: Full audit on uploaded CSV ──
@app.post("/audit")
async def audit_dataset(
    file: UploadFile = File(...),
    target_col: str = None,
    sensitive_cols: str = None,
    model_type: str = "auto"
):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")

    sensitive_list = [s.strip() for s in sensitive_cols.split(",")] if sensitive_cols else None

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        contents = await file.read()
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        report = run_fairness_audit(
            filepath=tmp_path,
            target_col=target_col or None,
            sensitive_cols=sensitive_list,
            model_type=model_type,
            output_dir="fairness_audit_output",
            apply_mitigation=True
        )
        return {"success": True, "report": report}
    except Exception as e:
        import traceback
        raise HTTPException(status_code=500, detail=traceback.format_exc())
    finally:
        os.unlink(tmp_path)

# ── Route 3: Predict on a single record ──
from pydantic import BaseModel
from typing import Any

class PredictRequest(BaseModel):
    data: dict[str, Any]

    class Config:
        json_schema_extra = {
            "example": {
                "data": {
                    "age": 35,
                    "income": 50000,
                    "gender": "Male",
                    "education": "Bachelors",
                    "experience": 10
                }
            }
        }

@app.post("/predict")
def predict(request: PredictRequest):
    try:
        result = predict_new(
            new_data=request.data,
            model_path="fairness_audit_output/model.pkl",
            scaler_path="fairness_audit_output/scaler.pkl",
            encoders_path="fairness_audit_output/encoders.pkl"
        )
        return {"success": True, "result": result}
    except Exception as e:
        import traceback
        raise HTTPException(status_code=500, detail=traceback.format_exc())
# ── Route 4: Get last saved report ──
@app.get("/report")
def get_last_report():
    report_path = "fairness_audit_output/fairness_report.json"
    if not os.path.exists(report_path):
        raise HTTPException(status_code=404, detail="No report found. Run /audit first.")
    with open(report_path) as f:
        return json.load(f)