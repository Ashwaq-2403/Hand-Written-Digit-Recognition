# Digit Recognition Web App

A web-based digit recognition system using TensorFlow, Keras, Flask, and the MNIST dataset. The app allows users to draw digits on the web UI and receive predictions, and supports feedback collection for misclassifications.

---

## Project Structure

```
digit-recognition/
├── app.py
├── requirements.txt
├── README.md
├── templates/
│   └── index.html
├── static/
│   ├── script.js
│   └── style.css
├── model/
│   ├── __init__.py
│   ├── train.py
│   ├── evaluate.py
│   ├── utils.py
│   ├── saved_model/
│   │   └── mnist_cnn.h5
│   └── plots/
│       └── training_history.png
├── collected_samples/
```

---

## Quick Start

### 1. Install dependencies

Make sure you are using Python 3.8–3.10 and have virtualenv enabled.  
All Python dependencies are pinned for compatibility:

```bash
pip install -r requirements.txt
```

### 2. (Re)train the Model (optional)

If you need to (re)train the model from scratch, use:

```bash
python model/train.py
```

This requires the MNIST dataset (automatically downloaded by Keras).

### 3. Start the Web Application

```bash
python app.py
```

This will launch the Flask app at [http://localhost:5000](http://localhost:5000).

### 4. Use the Web Interface

Open your browser to `http://localhost:5000`.  
Draw a digit in the canvas and click **Predict** to see the result.  
You can give feedback if the prediction is incorrect.

---

## Directory Descriptions

- `app.py`: Main Flask web server.
- `requirements.txt`: All required Python packages, including Flask/Keras compatible pin for Werkzeug.
- `model/`: Model scripts and support files.
  - `train.py`: Train and save a new CNN model.
  - `evaluate.py`: Evaluate model performance, plot confusion matrices.
  - `utils.py`: Utility functions for image preprocessing, predictions, feedback saving.
  - `saved_model/`: Stores the model (`mnist_cnn.h5`).
  - `plots/`: Plots generated during evaluation/training.
- `collected_samples/`: User-drawn images and feedback (created automatically).
- `static/` and `templates/`: For frontend files (`index.html`, JS, CSS).

---

## System & Compatibility Notes

- **Flask ≥2.2.x requires Werkzeug <3.0 for full compatibility!**
- Pin the Werkzeug version as shown below to prevent import errors.

---

## requirements.txt

```
tensorflow==2.10.0
keras==2.10.0
flask==2.2.3
Werkzeug==2.3.7
numpy==1.23.5
pillow==9.4.0
matplotlib==3.7.1
scikit-learn==1.2.2
```

---

## Training

To create a new model or update the model weights:

```bash
python model/train.py
```
Model will be saved under `model/saved_model/mnist_cnn.h5`.

---

## Evaluation

Evaluate and inspect the model:

```bash
python model/evaluate.py
```
Outputs accuracy, generates confusion matrix and misclassified plots.

---

## Feedback

User feedback and canvas images are saved to `collected_samples/`.

---

## Notes

- Make sure `collected_samples/` exists or is created by the app for proper feedback storage.
- When updating dependencies, always test for compatibility between Flask and Werkzeug.

---

## License

MIT or specify your license here.