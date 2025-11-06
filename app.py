from flask import Flask, render_template, request
import os
from your_model_script import run_pipeline  # This must match your backend file name

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html', fraud_count=None)

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    if file:
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)

        # Run your full pipeline (load, preprocess, model, charts)
        fraud_count, total, fraud_rate = run_pipeline(filepath)

        return render_template(
            'index.html',
            fraud_count=fraud_count,
            total=total,
            rate=round(fraud_rate, 2)
        )

    return render_template('index.html', fraud_count=None)

if __name__ == '__main__':
    app.run(debug=True)

