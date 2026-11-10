import io
import os
import sys
import pandas as pd
from flask import Flask, render_template, request, send_file

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.Pipeline.prediction_pipeline import PredictionPipeline

app = Flask(__name__, template_folder='Template')
app.config['TEMPLATES_AUTO_RELOAD'] = True
pipeline = PredictionPipeline()

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        return render_template('index.html')

    try:
        file = request.files.get('file')
        if file and file.filename:
            df = pd.read_csv(file)
            preds, confs = pipeline.predict(df)
            df['classification'] = preds
            df['confidence_score'] = [f"{c * 100:.2f}%" for c in confs]

            buffer = io.BytesIO()
            df.to_csv(buffer, index=False)
            buffer.seek(0)
            return send_file(buffer, mimetype='text/csv', as_attachment=True,
                             download_name='predictions_output.csv')

        f = request.form
        df = pd.DataFrame([{
            'Period Length': float(f.get('period_length', 0)),
            'RA': f.get('ra', '00h00m00s'),
            'Dec': f.get('dec', '+00d00m00s'),
            'Maximum magnitude': float(f.get('max_magnitude', 0)),
            'Minimum magnitude': float(f.get('mini_magnitude', 0)),
            'Amplitude': float(f.get('amplitude', 0)),
            'Sigma': float(f.get('sigma', 0.01)),
            'Chi squared': float(f.get('chi_square', 1.0)),
            'Classification count': float(f.get('classification_count', 1.0)),
        }])
        preds, confs = pipeline.predict(df)
        return render_template('index.html', prediction_result=preds[0],
                               confidence_score=f"{confs[0] * 100:.2f}%")

    except Exception as e:
        return render_template('index.html', error=str(e))

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5080, debug=True)