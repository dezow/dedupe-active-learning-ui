from flask import Flask, render_template, jsonify, request
import os
import csv
import re
import dedupe
from unidecode import unidecode
import uuid

# Initialize the Flask application
app = Flask(__name__)

# This is a simple in-memory dictionary to store session data.
SESSIONS = {}

def preProcess(column):
    """
    A helper function to clean and standardize a column of data.
    """
    if column is None:
        return None
    column = unidecode(str(column))
    column = re.sub(" +", " ", column)
    column = re.sub("\n", " ", column)
    column = column.strip().strip('"').strip("'").lower().strip()
    if not column:
        column = None
    return column

def readData(filename):
    """
    Reads and preprocesses data from a specified CSV file.
    """
    data_d = {}
    with open(filename, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            clean_row = {k: preProcess(v) for (k, v) in row.items()}
            if clean_row['Id']:
                row_id = int(clean_row['Id'])
                data_d[row_id] = clean_row
    return data_d

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/session', methods=['POST'])
def create_session():
    session_id = str(uuid.uuid4())
    
    input_file = 'data/csv_example_messy_input.csv'
    data_d = readData(input_file)

    # Define the fields that `dedupe` will use for matching.
    fields = [
        {'field': 'Site name', 'type': 'String'},
        {'field': 'Address', 'type': 'String'},
        {'field': 'Zip', 'type': 'Exact', 'has missing': True},
        {'field': 'Phone', 'type': 'String', 'has missing': True},
    ]

    deduper = dedupe.Dedupe(fields)
    deduper.prepare_training(data_d)

    SESSIONS[session_id] = {
        'deduper': deduper,
        'data': data_d,
        'unlabeled': list(deduper.uncertain_pairs()),
        'current_pair': None
    }

    return jsonify({'sessionId': session_id})

@app.route('/api/pair', methods=['GET'])
def get_pair():
    session_id = request.args.get('sessionId')
    if not session_id or session_id not in SESSIONS:
        return jsonify({'error': 'Invalid session ID'}), 400

    session = SESSIONS[session_id]
    deduper = session['deduper']

    if not session['unlabeled']:
        try:
            session['unlabeled'] = list(deduper.uncertain_pairs())
        except IndexError:
            return jsonify({'pair': None, 'isFinished': True})

    try:
        record_pair = session['unlabeled'].pop()
        session['current_pair'] = record_pair
        return jsonify({'pair': record_pair, 'isFinished': False})
    except IndexError:
        return jsonify({'pair': None, 'isFinished': True})

@app.route('/api/mark', methods=['POST'])
def mark_pair():
    payload = request.get_json()
    session_id = payload.get('sessionId')
    label = payload.get('label')

    if not session_id or session_id not in SESSIONS:
        return jsonify({'error': 'Invalid session ID'}), 400
    if label not in ['match', 'distinct', 'unsure']:
        return jsonify({'error': 'Invalid label'}), 400

    session = SESSIONS[session_id]
    deduper = session['deduper']
    record_pair = session.get('current_pair')

    if not record_pair:
        return jsonify({'error': 'No pair to mark'}), 400

    labeled_pair = {'match': [], 'distinct': []}
    if label == 'match':
        labeled_pair['match'].append(record_pair)
    elif label == 'distinct':
        labeled_pair['distinct'].append(record_pair)

    if label != 'unsure':
        deduper.mark_pairs(labeled_pair)

    session['current_pair'] = None
    return jsonify({'status': 'success'})

@app.route('/api/train', methods=['POST'])
def train_model():
    payload = request.get_json()
    session_id = payload.get('sessionId')
    if not session_id or session_id not in SESSIONS:
        return jsonify({'error': 'Invalid session ID'}), 400

    deduper = SESSIONS[session_id]['deduper']
    deduper.train()

    return jsonify({'status': 'training complete'})

@app.route('/api/finish', methods=['POST'])
def finish_session():
    payload = request.get_json()
    session_id = payload.get('sessionId')
    if not session_id or session_id not in SESSIONS:
        return jsonify({'error': 'Invalid session ID'}), 400

    session = SESSIONS[session_id]
    deduper = session['deduper']

    settings_file = f'{session_id}_learned_settings'
    training_file = f'{session_id}_training.json'

    with open(settings_file, 'wb') as sf:
        deduper.write_settings(sf)

    with open(training_file, 'w') as tf:
        deduper.write_training(tf)

    del SESSIONS[session_id]

    return jsonify({
        'status': 'session finished',
        'settingsFile': settings_file,
        'trainingFile': training_file
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

