""" Sign Language Interpreter - Single-file AI Project

What this is:

A single-file Flask + Flask-SocketIO app that lets you:

1. Collect hand landmark data from live webcam frames (client captures frames and sends to server).


2. Use MediaPipe on the server to extract 21 hand landmarks per detected hand.


3. Save labeled landmark sets to disk for dataset creation.


4. Train a lightweight TensorFlow model on the collected landmarks.


5. Run real-time inference over Socket.IO and show predictions in the browser.




Why this is a "very good" AI project:

Full pipeline: data collection -> training -> real-time inference

Uses MediaPipe for robust hand detection

Uses TensorFlow (Keras) for model training

Simple, reproducible, and easy to extend (swap model, augment data, add vocab)


How to use:

1. Install dependencies (Python 3.9+ recommended): pip install flask flask-socketio eventlet opencv-python mediapipe tensorflow numpy scikit-learn


2. Run: python sign_language_interpreter_single_file.py


3. Open your browser at http://localhost:5000

Use the UI buttons to collect samples for a label (e.g., "Hello", "Yes", "No").

Press "Train" to train the model on saved samples.

Toggle "Live predict" to see real-time predictions.




Notes & caveats:

This single-file is meant for learning and prototyping. For production, split into modules, secure endpoints, and use GPU for faster training.

The server receives base64-encoded images from the client and runs MediaPipe there. This avoids complex WebAssembly/MediaPipe JS setup.


"""

import os import io import base64 import json import time import threading from datetime import datetime from collections import deque

from flask import Flask, render_template_string, request, jsonify, send_from_directory from flask_socketio import SocketIO, emit import numpy as np import cv2

MediaPipe and TensorFlow imports

import mediapipe as mp from sklearn.model_selection import train_test_split from sklearn.preprocessing import LabelEncoder import tensorflow as tf from tensorflow.keras import layers, models

---------------------- Configuration ----------------------

DATA_DIR = 'sldata'           # where landmarks and metadata are stored MODEL_PATH = 'sl_model.h5'    # trained model file IMG_WIDTH = 640 IMG_HEIGHT = 480

os.makedirs(DATA_DIR, exist_ok=True)

---------------------- Flask + SocketIO ----------------------

app = Flask(name) app.config['SECRET_KEY'] = 'dev-sign-lang-secret' socketio = SocketIO(app, cors_allowed_origins='*', async_mode='eventlet')

---------------------- MediaPipe setup ----------------------

mp_hands = mp.solutions.hands mp_drawing = mp.solutions.drawing_utils

mp_hands_model = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)

---------------------- In-memory state ----------------------

collecting = False collect_label = None sample_counter = 0

A small ring buffer to smooth predictions

pred_buffer = deque(maxlen=5)

Load model if exists

model = None label_encoder = None

if os.path.exists(MODEL_PATH): try: model = models.load_model(MODEL_PATH) # load label encoder if os.path.exists(os.path.join(DATA_DIR, 'labels.json')): with open(os.path.join(DATA_DIR, 'labels.json'), 'r') as f: le_classes = json.load(f) label_encoder = LabelEncoder() label_encoder.classes_ = np.array(le_classes) print('Loaded model and label encoder.') except Exception as e: print('Could not load model:', e)

---------------------- Helpers ----------------------

def decode_base64_image(dataurl): header, encoded = dataurl.split(',', 1) data = base64.b64decode(encoded) arr = np.frombuffer(data, np.uint8) img = cv2.imdecode(arr, cv2.IMREAD_COLOR) return img

def extract_hand_landmarks_batched(image): """ Returns normalized landmark array of shape (63,) if hand found, else None. 21 landmarks * (x,y,z) -> 63. We normalize by image width/height so values are scale invariant. """ img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) results = mp_hands_model.process(img_rgb) if not results.multi_hand_landmarks: return None # pick the first hand hand = results.multi_hand_landmarks[0] h, w, _ = image.shape lm = [] for lm_pt in hand.landmark: lm.append(lm_pt.x) lm.append(lm_pt.y) lm.append(lm_pt.z) return np.array(lm, dtype=np.float32)

def save_sample(label, landmarks): global sample_counter now = datetime.utcnow().strftime('%Y%m%d%H%M%S%f') fn = f'{label}_{now}.npy' np.save(os.path.join(DATA_DIR, fn), landmarks) sample_counter += 1

def load_dataset(): files = [f for f in os.listdir(DATA_DIR) if f.endswith('.npy')] X = [] y = [] for f in files: parts = f.split('_') label = parts[0] arr = np.load(os.path.join(DATA_DIR, f)) if arr.shape[0] == 63: X.append(arr) y.append(label) if len(X) == 0: return None, None X = np.vstack(X) y = np.array(y) return X, y

def build_model(input_shape, n_classes): model = models.Sequential([ layers.Input(shape=input_shape), layers.BatchNormalization(), layers.Dense(128, activation='relu'), layers.Dropout(0.3), layers.Dense(64, activation='relu'), layers.Dropout(0.2), layers.Dense(n_classes, activation='softmax') ]) model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy']) return model

---------------------- Flask routes ----------------------

INDEX_HTML = ''' <!doctype html>

<html>
<head>
  <meta charset="utf-8" />
  <title>Sign Language Interpreter (Single-file)</title>
  <style>
    body{font-family: Arial; display:flex; gap:20px; padding:20px}
    #left{width:640px}
    #right{flex:1}
    video{border:1px solid #ddd}
    button{margin:5px}
    .label-btn{display:inline-block;padding:8px 12px;margin:6px;background:#eee;border-radius:6px;cursor:pointer}
  </style>
</head>
<body>
  <div id="left">
    <h2>Camera</h2>
    <video id="video" width="640" height="480" autoplay muted></video>
    <div>
      <button id="startCollect">Start Collect</button>
      <button id="stopCollect">Stop Collect</button>
      <button id="train">Train</button>
      <button id="togglePredict">Toggle Live Predict</button>
    </div>
    <div>
      <input id="labelInput" placeholder="Label name (e.g. Hello)" />
      <button id="setLabel">Set Label</button>
    </div>
    <div id="status"></div>
  </div>  <div id="right">
    <h2>Controls & Results</h2>
    <div>
      <strong>Current Label:</strong> <span id="currentLabel">(none)</span>
    </div>
    <div>
      <strong>Samples collected:</strong> <span id="sampleCount">0</span>
    </div>
    <h3>Prediction</h3>
    <div id="prediction">(no predictions)</div>
    <h3>Instructions</h3>
    <ol>
      <li>Enter a label, click <em>Set Label</em>.</li>
      <li>Click <em>Start Collect</em> and perform the gesture in front of the camera.</li>
      <li>Collect multiple samples per label (>=20 recommended).
      <li>Click <em>Train</em> and wait. Training happens on the server.</li>
      <li>Toggle live prediction to see results.</li>
    </ol>
  </div>  <script src="https://cdn.socket.io/4.5.0/socket.io.min.js"></script>  <script>
    const video = document.getElementById('video');
    const startCollect = document.getElementById('startCollect');
    const stopCollect = document.getElementById('stopCollect');
    const trainBtn = document.getElementById('train');
    const togglePredict = document.getElementById('togglePredict');
    const setLabelBtn = document.getElementById('setLabel');
    const labelInput = document.getElementById('labelInput');
    const currentLabelSpan = document.getElementById('currentLabel');
    const sampleCountSpan = document.getElementById('sampleCount');
    const predictionDiv = document.getElementById('prediction');
    const statusDiv = document.getElementById('status');

    let streaming = false;
    let sendInterval = null;
    let socket = io();
    let livePredict = false;

    async function startCamera(){
      const stream = await navigator.mediaDevices.getUserMedia({video:{width:640,height:480}, audio:false});
      video.srcObject = stream;
      await video.play();
      streaming = true;
    }

    startCamera();

    function getFrameDataURL(){
      const canvas = document.createElement('canvas');
      canvas.width = 640; canvas.height = 480;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      return canvas.toDataURL('image/jpeg', 0.6);
    }

    startCollect.onclick = ()=>{
      if(!labelInput.value){ alert('Set label first'); return; }
      socket.emit('start_collect', {label: labelInput.value});
      statusDiv.innerText = 'Started collecting for ' + labelInput.value;
      // send frames every 250ms
      sendInterval = setInterval(()=>{
        const dataurl = getFrameDataURL();
        socket.emit('frame', {image: dataurl});
      }, 250);
    };

    stopCollect.onclick = ()=>{
      socket.emit('stop_collect');
      statusDiv.innerText = 'Stopped collecting';
      if(sendInterval){ clearInterval(sendInterval); sendInterval=null; }
    };

    setLabelBtn.onclick = ()=>{
      const v = labelInput.value.trim();
      if(!v) return;
      currentLabelSpan.innerText = v;
      socket.emit('set_label', {label:v});
    };

    trainBtn.onclick = ()=>{
      statusDiv.innerText = 'Training started... (may take a while)';
      fetch('/train', {method:'POST'}).then(r=>r.json()).then(j=>{
        statusDiv.innerText = 'Training finished: ' + j.status + '\n' + (j.message||'');
      }).catch(e=>{statusDiv.innerText = 'Train error: '+e});
    };

    togglePredict.onclick = ()=>{
      livePredict = !livePredict;
      if(livePredict){
        socket.emit('start_predict');
        // send frames
        sendInterval = setInterval(()=>{
          const dataurl = getFrameDataURL();
          socket.emit('frame', {image: dataurl});
        }, 150);
        statusDiv.innerText = 'Live predict ON';
      } else {
        socket.emit('stop_predict');
        if(sendInterval){ clearInterval(sendInterval); sendInterval=null; }
        statusDiv.innerText = 'Live predict OFF';
      }
    };

    socket.on('sample_saved', data=>{
      sampleCountSpan.innerText = data.count;
    });

    socket.on('prediction', data=>{
      predictionDiv.innerText = `${data.label} (${(data.confidence*100).toFixed(1)}%)`;
    });

    socket.on('status', data=>{
      statusDiv.innerText = data;
    });

  </script></body>
</html>
'''@app.route('/') def index(): return render_template_string(INDEX_HTML)

@app.route('/download_dataset') def download_dataset(): # not implemented for brevity return jsonify({'status':'not implemented'})

---------------------- SocketIO events ----------------------

@socketio.on('connect') def on_connect(): emit('status', 'Connected to server')

@socketio.on('set_label') def on_set_label(data): global collect_label collect_label = data.get('label') emit('status', f'Label set to {collect_label}')

@socketio.on('start_collect') def on_start_collect(data): global collecting, collect_label collect_label = data.get('label') or collect_label collecting = True emit('status', f'Started collecting for {collect_label}')

@socketio.on('stop_collect') def on_stop_collect(): global collecting, collect_label collecting = False collect_label = None emit('status', 'Stopped collection')

@socketio.on('start_predict') def on_start_predict(): emit('status', 'Started live prediction')

@socketio.on('stop_predict') def on_stop_predict(): emit('status', 'Stopped live prediction')

@socketio.on('frame') def on_frame(data): """ Receives base64 image from client, decodes, runs MediaPipe, optionally saves sample, optionally runs prediction. """ global collecting, collect_label, model, label_encoder try: img = decode_base64_image(data['image']) except Exception as e: emit('status', f'Invalid image: {e}') return lm = extract_hand_landmarks_batched(img) if lm is None: emit('status', 'No hand detected') return # if collecting -> save sample if collecting and collect_label: save_sample(collect_label, lm) # count saved total = len([f for f in os.listdir(DATA_DIR) if f.endswith('.npy')]) emit('sample_saved', {'count': total})

# if model loaded and client requested prediction, run
if model is not None:
    x = np.expand_dims(lm, axis=0)
    preds = model.predict(x, verbose=0)[0]
    idx = np.argmax(preds)
    confidence = float(preds[idx])
    label = label_encoder.classes_[idx] if label_encoder is not None else str(idx)
    # smoothing
    pred_buffer.append((label, confidence))
    # average smoothing: choose most common top label in buffer
    labels = [p[0] for p in pred_buffer]
    final_label = max(set(labels), key=labels.count)
    # average confidence for final_label
    confs = [c for l, c in pred_buffer if l == final_label]
    avg_conf = float(np.mean(confs)) if confs else confidence
    emit('prediction', {'label': final_label, 'confidence': avg_conf})

---------------------- Training endpoint ----------------------

@app.route('/train', methods=['POST']) def train_route(): def train_background(): global model, label_encoder X, y = load_dataset() if X is None: print('No data found') return # encode labels label_encoder = LabelEncoder() y_enc = label_encoder.fit_transform(y) # save labels with open(os.path.join(DATA_DIR, 'labels.json'), 'w') as f: json.dump(label_encoder.classes_.tolist(), f) input_shape = (X.shape[1],) n_classes = len(label_encoder.classes_) m = build_model(input_shape, n_classes) X_train, X_val, y_train, y_val = train_test_split(X, y_enc, test_size=0.2, random_state=42, stratify=y_enc) # train m.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=30, batch_size=16) m.save(MODEL_PATH) model = m print('Training complete, model saved.')

# run training in a background thread so request returns quickly
t = threading.Thread(target=train_background, daemon=True)
t.start()
return jsonify({'status':'training_started', 'message':'Training running in background thread (check server logs).'})

---------------------- CLI helper for quick training ----------------------

if name == 'main': print('Starting Sign Language Interpreter server...') print('Open http://localhost:5000 in your browser') socketio.run(app, host='0.0.0.0', port=5000)

