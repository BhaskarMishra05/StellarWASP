import os
import uuid
from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
import pandas as pd

from src.exception import CustomException
from src.logger import logging
from src.pipeline.prediction_pipeline import CustomData, PredictionPipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "Template"),
)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "stellarwasp-dev-secret-key")

UPLOAD_DIR = os.path.join(BASE_DIR, "archive", "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "archive", "predictions")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

pipeline = PredictionPipeline()


@app.route("/", methods=["GET"])
def home():
    """Landing / intro page."""
    return render_template("home.html")


@app.route("/explore", methods=["GET"])
def explore():
    """Prediction workspace (single manual entry & bulk CSV upload)."""
    tab = request.args.get("tab", "manual")
    if tab not in ("manual", "bulk"):
        tab = "manual"
    return render_template("index.html", active_tab=tab)


@app.route("/predict/manual", methods=["POST"])
def predict_manual():
    """Mode 1: Single manual star entry from the web form."""
    try:
        form = request.form

        star_id = form.get("star_id") or form.get("id") or "MANUAL_INPUT_1"
        period_length = form.get("period_length", "").strip()
        ra = form.get("ra", "").strip()
        dec = form.get("dec", "").strip()
        max_magnitude = form.get("max_magnitude", "").strip()
        mini_magnitude = form.get("mini_magnitude", "").strip()
        mean_magnitude = form.get("mean_magnitude", "").strip()
        amplitude = form.get("amplitude", "").strip()
        folding_flag = form.get("folding_flag", "Uncertain").strip() or "Uncertain"
        sigma = form.get("sigma", "0.0").strip() or "0.0"
        class_count = form.get("class_count", "3").strip() or "3"

        required_fields = {
            "Period Length": period_length,
            "RA": ra,
            "Dec": dec,
            "Maximum magnitude": max_magnitude,
            "Minimum magnitude": mini_magnitude,
            "Mean magnitude": mean_magnitude,
            "Amplitude": amplitude,
        }
        missing = [label for label, val in required_fields.items() if val == ""]
        if missing:
            flash(f"Please fill in required fields: {', '.join(missing)}", "error")
            return redirect(url_for("explore", tab="manual"))

        custom_data = CustomData(
            period_length=period_length,
            ra=ra,
            dec=dec,
            max_magnitude=max_magnitude,
            mini_magnitude=mini_magnitude,
            mean_magnitude=mean_magnitude,
            amplitude=amplitude,
            folding_flag=folding_flag,
            sigma=sigma,
            class_count=class_count,
            star_id=star_id,
        )

        prediction = pipeline.predict_single(custom_data)
        logging.info(f"Manual prediction for {star_id}: {prediction}")

        return render_template(
            "index.html",
            manual_result=prediction,
            manual_input={
                "star_id": star_id,
                "period_length": period_length,
                "ra": ra,
                "dec": dec,
                "max_magnitude": max_magnitude,
                "mini_magnitude": mini_magnitude,
                "mean_magnitude": mean_magnitude,
                "amplitude": amplitude,
                "folding_flag": folding_flag,
                "sigma": sigma,
                "class_count": class_count,
            },
            active_tab="manual",
        )

    except Exception as e:
        logging.error(f"Manual prediction failed: {e}")
        flash(f"Prediction error: {e}", "error")
        return redirect(url_for("explore", tab="manual"))


@app.route("/predict/bulk", methods=["POST"])
def predict_bulk():
    """Mode 2: Bulk CSV upload -> generates a new CSV with a 'class' column."""
    try:
        if "csv_file" not in request.files:
            flash("No file part found in request.", "error")
            return redirect(url_for("explore", tab="bulk"))

        file = request.files["csv_file"]
        if not file or file.filename == "":
            flash("Please select a CSV file to upload.", "error")
            return redirect(url_for("explore", tab="bulk"))

        if not file.filename.lower().endswith(".csv"):
            flash("Only .csv files are supported.", "error")
            return redirect(url_for("explore", tab="bulk"))

        token = uuid.uuid4().hex[:8]
        safe_stem = os.path.splitext(os.path.basename(file.filename))[0]
        upload_path = os.path.join(UPLOAD_DIR, f"{safe_stem}_{token}.csv")
        file.save(upload_path)

        df = pd.read_csv(upload_path)
        if df.empty:
            flash("The uploaded CSV file is empty.", "error")
            return redirect(url_for("explore", tab="bulk"))

        output_filename = f"{safe_stem}_predicted_{token}.csv"
        result_df, saved_path = pipeline.predict_bulk(
            df=df,
            output_filename=output_filename,
            save_file=True,
        )

        preview_cols = [
            c
            for c in ["SuperWASP ID", "id", "class", "category", "confidence"]
            if c in result_df.columns
        ]
        if not preview_cols:
            preview_cols = result_df.columns.tolist()[:6]
        preview_records = result_df[preview_cols].head(15).to_dict(orient="records")
        class_counts = result_df["class"].value_counts().to_dict()

        return render_template(
            "index.html",
            bulk_summary={
                "total_rows": len(result_df),
                "class_counts": class_counts,
                "output_filename": output_filename,
                "saved_path": saved_path,
                "preview_cols": preview_cols,
                "preview_rows": preview_records,
            },
            active_tab="bulk",
        )

    except Exception as e:
        logging.error(f"Bulk prediction failed: {e}")
        flash(f"Bulk prediction error: {e}", "error")
        return redirect(url_for("explore", tab="bulk"))


@app.route("/download/<path:filename>", methods=["GET"])
def download_prediction(filename: str):
    """Downloads the newly generated bulk prediction CSV."""
    safe_name = os.path.basename(filename)
    full_path = os.path.abspath(os.path.join(OUTPUT_DIR, safe_name))
    allowed_dir = os.path.abspath(OUTPUT_DIR)

    if not full_path.startswith(allowed_dir + os.sep) or not os.path.exists(full_path):
        flash("Requested prediction file was not found.", "error")
        return redirect(url_for("explore", tab="bulk"))

    return send_file(
        full_path,
        mimetype="text/csv",
        as_attachment=True,
        download_name=safe_name,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)