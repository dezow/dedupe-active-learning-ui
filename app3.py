from flask import Flask, render_template, jsonify, request
import os
import csv
import re
import dedupe
from unidecode import unidecode
import uuid
import logging
import threading
import time
from datetime import datetime

# Initialize the Flask application
app = Flask(__name__)

# Configure detailed logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('dedupe_app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Enhanced session storage with status tracking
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
    logger.info(f"Starting to read data from {filename}")
    data_d = {}
    
    try:
        with open(filename, encoding='utf-8') as f:
            reader = csv.DictReader(f)
            row_count = 0
            
            for row in reader:
                clean_row = {k: preProcess(v) for (k, v) in row.items()}
                if clean_row.get('Id'):
                    try:
                        row_id = int(clean_row['Id'])
                        data_d[row_id] = clean_row
                        row_count += 1
                        
                        if row_count % 500 == 0:
                            logger.info(f"Processed {row_count} records...")
                            
                    except ValueError:
                        logger.warning(f"Invalid ID value: {clean_row['Id']}")
                        continue
                        
        logger.info(f"Successfully loaded {len(data_d)} records from {filename}")
        return data_d
        
    except Exception as e:
        logger.error(f"Error reading data from {filename}: {str(e)}")
        raise

def prepare_training_async(session_id, data_d, fields):
    """
    Asynchronously prepare training data to avoid blocking the web request.
    """
    try:
        logger.info(f"Session {session_id}: Starting async training preparation with {len(data_d)} records")
        
        # Update session status
        SESSIONS[session_id]['status'] = 'preparing'
        SESSIONS[session_id]['message'] = 'Initializing deduplication model...'
        
        # Create deduper with fields
        logger.info(f"Session {session_id}: Creating Dedupe object with fields: {[f.field for f in fields]}")
        deduper = dedupe.Dedupe(fields)
        
        # *** ADD BLOCKING RULES HERE FOR PERFORMANCE ***
        logger.info(f"Session {session_id}: Adding blocking rules for performance optimization")
        SESSIONS[session_id]['message'] = 'Adding blocking rules to improve performance...'
        
        # Blocking rules significantly reduce the number of record pairs to compare
        # Only records that pass these predicates will be compared to each other
        try:
            # Exact match on ZIP code - only compare records with same ZIP
            deduper.add_block_rule(dedupe.predicates.wholeFieldPredicate, 'Zip')
            logger.info(f"Session {session_id}: Added ZIP code blocking rule")
            
            # Common 3-grams in Site name - only compare records with similar site names
            deduper.add_block_rule(dedupe.predicates.commonThreeGram, 'Site name')
            logger.info(f"Session {session_id}: Added Site name 3-gram blocking rule")
            
            # Common 3-grams in Address - only compare records with similar addresses
            deduper.add_block_rule(dedupe.predicates.commonThreeGram, 'Address')
            logger.info(f"Session {session_id}: Added Address 3-gram blocking rule")
            
            # Optional: Add phone number blocking if phone numbers are well-formatted
            # deduper.add_block_rule(dedupe.predicates.wholeFieldPredicate, 'Phone')
            
            # Optional: Add agency blocking for organizational grouping
            # deduper.add_block_rule(dedupe.predicates.wholeFieldPredicate, 'Agency')
            
        except Exception as e:
            logger.warning(f"Session {session_id}: Error adding blocking rules: {str(e)}")
            # Continue without blocking rules if there's an issue
        
        # Sample the data if it's very large (optional - for very large datasets)
        if len(data_d) > 5000:
            logger.info(f"Session {session_id}: Large dataset detected ({len(data_d)} records). Blocking rules will help significantly.")
        
        SESSIONS[session_id]['message'] = 'Preparing training data (this may take several minutes)...'
        
        # This is the expensive operation - but blocking rules make it much faster
        logger.info(f"Session {session_id}: Calling prepare_training() - this may take several minutes")
        start_time = time.time()
        deduper.prepare_training(data_d)
        end_time = time.time()
        
        logger.info(f"Session {session_id}: prepare_training() completed in {end_time - start_time:.2f} seconds")
        
        # Get initial uncertain pairs
        SESSIONS[session_id]['message'] = 'Generating initial record pairs...'
        logger.info(f"Session {session_id}: Getting initial uncertain pairs")
        
        try:
            uncertain_pairs = list(deduper.uncertain_pairs())
            logger.info(f"Session {session_id}: Generated {len(uncertain_pairs)} uncertain pairs")
        except Exception as e:
            logger.error(f"Session {session_id}: Error generating uncertain pairs: {str(e)}")
            uncertain_pairs = []
        
        # Update session with completed training preparation
        SESSIONS[session_id].update({
            'deduper': deduper,
            'unlabeled': uncertain_pairs,
            'status': 'ready',
            'message': 'Ready for labeling',
            'current_pair': None
        })
        
        logger.info(f"Session {session_id}: Training preparation completed successfully")
        
    except Exception as e:
        logger.error(f"Session {session_id}: Error in async training preparation: {str(e)}")
        SESSIONS[session_id]['status'] = 'error'
        SESSIONS[session_id]['message'] = f'Error: {str(e)}'

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/session', methods=['POST'])
def create_session():
    """
    Create a new session and start async training preparation.
    """
    session_id = str(uuid.uuid4())
    logger.info(f"Creating new session: {session_id}")
    
    try:
        # Updated file path for your new CSV format
        input_file = 'data/csv_example_messy_input.csv'  # Change this to your actual filename
        
        # Check if file exists
        if not os.path.exists(input_file):
            logger.error(f"Input file not found: {input_file}")
            return jsonify({'error': f'Input file not found: {input_file}'}), 400
        
        # Read data
        data_d = readData(input_file)
        
        if not data_d:
            logger.error(f"No valid data found in {input_file}")
            return jsonify({'error': 'No valid data found in input file'}), 400
        
        # Define fields with blocking rules consideration
        fields = [
            dedupe.variables.String('Site name'),
            dedupe.variables.String('Address'),
            dedupe.variables.Exact('Zip', has_missing=True),
            dedupe.variables.String('Phone', has_missing=True),
            dedupe.variables.String('Program Name', has_missing=True),
            dedupe.variables.String('Agency', has_missing=True),
            dedupe.variables.String('Director', has_missing=True),
            dedupe.variables.String('Email Address', has_missing=True),
        ]
        
        # Initialize session with status tracking
        SESSIONS[session_id] = {
            'data': data_d,
            'status': 'initializing',
            'message': 'Starting session initialization...',
            'created_at': datetime.now(),
            'record_count': len(data_d)
        }
        
        # Start async training preparation
        logger.info(f"Session {session_id}: Starting async training preparation thread")
        training_thread = threading.Thread(
            target=prepare_training_async,
            args=(session_id, data_d, fields)
        )
        training_thread.daemon = True
        training_thread.start()
        
        return jsonify({
            'sessionId': session_id,
            'status': 'initializing',
            'recordCount': len(data_d)
        })
        
    except Exception as e:
        logger.error(f"Error creating session {session_id}: {str(e)}")
        return jsonify({'error': f'Error creating session: {str(e)}'}), 500

@app.route('/api/session/status', methods=['GET'])
def get_session_status():
    """
    Get the current status of a session's training preparation.
    """
    session_id = request.args.get('sessionId')
    if not session_id or session_id not in SESSIONS:
        return jsonify({'error': 'Invalid session ID'}), 400
    
    session = SESSIONS[session_id]
    return jsonify({
        'status': session.get('status', 'unknown'),
        'message': session.get('message', ''),
        'recordCount': session.get('record_count', 0)
    })

@app.route('/api/pair', methods=['GET'])
def get_pair():
    session_id = request.args.get('sessionId')
    if not session_id or session_id not in SESSIONS:
        logger.error(f"Invalid session ID: {session_id}")
        return jsonify({'error': 'Invalid session ID'}), 400

    session = SESSIONS[session_id]
    
    # Check if session is ready
    if session.get('status') != 'ready':
        logger.warning(f"Session {session_id} not ready, status: {session.get('status')}")
        return jsonify({'error': 'Session not ready', 'status': session.get('status')}), 400
    
    deduper = session.get('deduper')
    if not deduper:
        logger.error(f"Session {session_id}: No deduper found")
        return jsonify({'error': 'Deduper not initialized'}), 400

    logger.info(f"Session {session_id}: Getting next pair, {len(session['unlabeled'])} pairs remaining")

    if not session['unlabeled']:
        try:
            logger.info(f"Session {session_id}: Buffer empty, getting new uncertain pairs")
            session['unlabeled'] = list(deduper.uncertain_pairs())
            logger.info(f"Session {session_id}: Retrieved {len(session['unlabeled'])} new pairs")
        except Exception as e:
            logger.error(f"Session {session_id}: Error getting uncertain pairs: {str(e)}")
            return jsonify({'pair': None, 'isFinished': True})

    try:
        record_pair = session['unlabeled'].pop()
        session['current_pair'] = record_pair
        logger.info(f"Session {session_id}: Serving pair with IDs {record_pair[0].get('Id', 'unknown')} and {record_pair[1].get('Id', 'unknown')}")
        return jsonify({'pair': record_pair, 'isFinished': False})
    except IndexError:
        logger.info(f"Session {session_id}: No more pairs available")
        return jsonify({'pair': None, 'isFinished': True})

@app.route('/api/mark', methods=['POST'])
def mark_pair():
    payload = request.get_json()
    session_id = payload.get('sessionId')
    label = payload.get('label')

    if not session_id or session_id not in SESSIONS:
        logger.error(f"Invalid session ID: {session_id}")
        return jsonify({'error': 'Invalid session ID'}), 400
    if label not in ['match', 'distinct', 'unsure']:
        logger.error(f"Invalid label: {label}")
        return jsonify({'error': 'Invalid label'}), 400

    session = SESSIONS[session_id]
    deduper = session.get('deduper')
    record_pair = session.get('current_pair')

    if not record_pair:
        logger.error(f"Session {session_id}: No pair to mark")
        return jsonify({'error': 'No pair to mark'}), 400

    logger.info(f"Session {session_id}: Marking pair as '{label}'")

    labeled_pair = {'match': [], 'distinct': []}
    if label == 'match':
        labeled_pair['match'].append(record_pair)
    elif label == 'distinct':
        labeled_pair['distinct'].append(record_pair)

    if label != 'unsure':
        try:
            deduper.mark_pairs(labeled_pair)
            logger.info(f"Session {session_id}: Successfully marked pair as '{label}'")
        except Exception as e:
            logger.error(f"Session {session_id}: Error marking pair: {str(e)}")
            return jsonify({'error': f'Error marking pair: {str(e)}'}), 500

    session['current_pair'] = None
    return jsonify({'status': 'success'})

@app.route('/api/train', methods=['POST'])
def train_model():
    payload = request.get_json()
    session_id = payload.get('sessionId')
    if not session_id or session_id not in SESSIONS:
        return jsonify({'error': 'Invalid session ID'}), 400

    logger.info(f"Session {session_id}: Starting model training")
    
    try:
        deduper = SESSIONS[session_id]['deduper']
        start_time = time.time()
        deduper.train()
        end_time = time.time()
        
        logger.info(f"Session {session_id}: Model training completed in {end_time - start_time:.2f} seconds")
        return jsonify({'status': 'training complete'})
        
    except Exception as e:
        logger.error(f"Session {session_id}: Error during training: {str(e)}")
        return jsonify({'error': f'Training failed: {str(e)}'}), 500

@app.route('/api/finish', methods=['POST'])
def finish_session():
    payload = request.get_json()
    session_id = payload.get('sessionId')
    if not session_id or session_id not in SESSIONS:
        return jsonify({'error': 'Invalid session ID'}), 400

    logger.info(f"Session {session_id}: Finishing session and saving files")
    
    try:
        session = SESSIONS[session_id]
        deduper = session['deduper']

        settings_file = f'{session_id}_learned_settings'
        training_file = f'{session_id}_training.json'

        with open(settings_file, 'wb') as sf:
            deduper.write_settings(sf)
            logger.info(f"Session {session_id}: Saved settings to {settings_file}")

        with open(training_file, 'w') as tf:
            deduper.write_training(tf)
            logger.info(f"Session {session_id}: Saved training data to {training_file}")

        del SESSIONS[session_id]
        logger.info(f"Session {session_id}: Session cleaned up")

        return jsonify({
            'status': 'session finished',
            'settingsFile': settings_file,
            'trainingFile': training_file
        })
        
    except Exception as e:
        logger.error(f"Session {session_id}: Error finishing session: {str(e)}")
        return jsonify({'error': f'Error finishing session: {str(e)}'}), 500

if __name__ == '__main__':
    logger.info("Starting Flask application")
    app.run(debug=True, host='0.0.0.0', port=5000)
