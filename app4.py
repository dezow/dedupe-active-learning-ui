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
import sys

# Initialize the Flask application
app = Flask(__name__)

# Create custom formatter with emojis and colors
class EmojiFormatter(logging.Formatter):
    def format(self, record):
        # Add emojis based on log level
        emoji_map = {
            'DEBUG': '🐛',
            'INFO': '📝',
            'WARNING': '⚠️',
            'ERROR': '❌',
            'CRITICAL': '💥'
        }
        
        # Add context emojis
        if 'Session' in record.getMessage():
            if 'Starting' in record.getMessage():
                emoji = '🚀'
            elif 'completed' in record.getMessage():
                emoji = '✅'
            elif 'Error' in record.getMessage():
                emoji = '❌'
            elif 'pair' in record.getMessage():
                emoji = '🔍'
            elif 'marked' in record.getMessage():
                emoji = '✏️'
            else:
                emoji = '📊'
        else:
            emoji = emoji_map.get(record.levelname, '📝')
        
        # Format the message
        original = super().format(record)
        
        # Add separators for different types of operations
        if 'Starting Flask application' in record.getMessage():
            return f"\n{'='*60}\n{emoji} {original}\n{'='*60}"
        elif 'Creating new session' in record.getMessage():
            return f"\n{'-'*40}\n{emoji} {original}"
        elif 'Training preparation completed' in record.getMessage():
            return f"{emoji} {original}\n{'-'*40}"
        else:
            return f"{emoji} {original}"

# Configure enhanced logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# File handler
file_handler = logging.FileHandler('dedupe_app.log')
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(EmojiFormatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))

# Console handler
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(EmojiFormatter('%(asctime)s - %(levelname)s - %(message)s'))

# Add handlers to logger
logger.addHandler(file_handler)
logger.addHandler(console_handler)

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
    logger.info(f"📂 Starting to read data from {filename}")
    data_d = {}
    
    try:
        with open(filename, encoding='utf-8') as f:
            reader = csv.DictReader(f)
            row_count = 0
            start_time = time.time()
            
            for row in reader:
                clean_row = {k: preProcess(v) for (k, v) in row.items()}
                if clean_row.get('Id'):
                    try:
                        row_id = int(clean_row['Id'])
                        data_d[row_id] = clean_row
                        row_count += 1
                        
                        if row_count % 100 == 0:
                            logger.info(f"📊 Processed {row_count} records...")
                            
                    except ValueError:
                        logger.warning(f"⚠️ Invalid ID value: {clean_row['Id']}")
                        continue
                        
        end_time = time.time()
        logger.info(f"✅ Successfully loaded {len(data_d)} records from {filename} in {end_time - start_time:.2f}s")
        return data_d
        
    except Exception as e:
        logger.error(f"❌ Error reading data from {filename}: {str(e)}")
        raise

def prepare_training_async(session_id, data_d, fields):
    """
    Asynchronously prepare training data to avoid blocking the web request.
    """
    try:
        session_short_id = session_id[:8]
        logger.info(f"🚀 Session [{session_short_id}]: Starting async training preparation with {len(data_d)} records")
        
        # Update session status
        SESSIONS[session_id]['status'] = 'preparing'
        SESSIONS[session_id]['message'] = '🔧 Initializing deduplication model...'
        
        # Create deduper with fields
        logger.info(f"🛠️ Session [{session_short_id}]: Creating Dedupe object with {len(fields)} fields")
        logger.info(f"📋 Session [{session_short_id}]: Fields: {[f.field for f in fields]}")
        
        start_dedupe_time = time.time()
        deduper = dedupe.Dedupe(fields)
        
        # Note: Modern dedupe versions automatically create blocking predicates
        # No need for manual add_block_rule calls
        logger.info(f"⚡ Session [{session_short_id}]: Dedupe object created, automatic blocking will be used")
        
        SESSIONS[session_id]['message'] = '🧠 Preparing training data (analyzing record patterns)...'
        
        logger.info(f"🔄 Session [{session_short_id}]: Calling prepare_training() - analyzing {len(data_d)} records")
        prepare_start = time.time()
        deduper.prepare_training(data_d)
        prepare_end = time.time()
        
        logger.info(f"✅ Session [{session_short_id}]: prepare_training() completed in {prepare_end - prepare_start:.2f}s")
        
        # Get initial uncertain pairs
        SESSIONS[session_id]['message'] = '🔍 Generating initial record pairs for labeling...'
        logger.info(f"🎯 Session [{session_short_id}]: Generating uncertain pairs for manual labeling")
        
        pairs_start = time.time()
        try:
            uncertain_pairs = list(deduper.uncertain_pairs())
            pairs_end = time.time()
            logger.info(f"📊 Session [{session_short_id}]: Generated {len(uncertain_pairs)} uncertain pairs in {pairs_end - pairs_start:.2f}s")
        except Exception as e:
            logger.error(f"❌ Session [{session_short_id}]: Error generating uncertain pairs: {str(e)}")
            uncertain_pairs = []
        
        total_time = time.time() - start_dedupe_time
        
        # Update session with completed training preparation
        SESSIONS[session_id].update({
            'deduper': deduper,
            'unlabeled': uncertain_pairs,
            'status': 'ready',
            'message': '🎉 Ready for labeling!',
            'current_pair': None,
            'preparation_time': total_time,
            'pairs_generated': len(uncertain_pairs)
        })
        
        logger.info(f"🎉 Session [{session_short_id}]: Training preparation completed successfully!")
        logger.info(f"📈 Session [{session_short_id}]: Total preparation time: {total_time:.2f}s")
        logger.info(f"🔢 Session [{session_short_id}]: Ready to label {len(uncertain_pairs)} record pairs")
        
    except Exception as e:
        session_short_id = session_id[:8]
        logger.error(f"💥 Session [{session_short_id}]: Critical error in training preparation: {str(e)}")
        SESSIONS[session_id]['status'] = 'error'
        SESSIONS[session_id]['message'] = f'❌ Error: {str(e)}'

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/session', methods=['POST'])
def create_session():
    """
    Create a new session and start async training preparation.
    """
    session_id = str(uuid.uuid4())
    session_short_id = session_id[:8]
    logger.info(f"🆕 Creating new session: [{session_short_id}]")
    
    try:
        # Updated file path for your new CSV format
        input_file = 'data/csv_example_messy_input.csv'  # Change this to your actual filename
        
        # Check if file exists
        if not os.path.exists(input_file):
            logger.error(f"📁 Input file not found: {input_file}")
            return jsonify({'error': f'Input file not found: {input_file}'}), 400
        
        logger.info(f"📂 Session [{session_short_id}]: Using input file: {input_file}")
        
        # Read data
        data_d = readData(input_file)
        
        if not data_d:
            logger.error(f"📊 Session [{session_short_id}]: No valid data found in {input_file}")
            return jsonify({'error': 'No valid data found in input file'}), 400
        
        # Define fields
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
            'message': '🚀 Starting session initialization...',
            'created_at': datetime.now(),
            'record_count': len(data_d),
            'labeled_pairs': 0,
            'matches_found': 0,
            'distincts_found': 0
        }
        
        logger.info(f"💾 Session [{session_short_id}]: Session data initialized with {len(data_d)} records")
        
        # Start async training preparation
        logger.info(f"🧵 Session [{session_short_id}]: Starting background training thread")
        training_thread = threading.Thread(
            target=prepare_training_async,
            args=(session_id, data_d, fields),
            name=f"Training-{session_short_id}"
        )
        training_thread.daemon = True
        training_thread.start()
        
        logger.info(f"✅ Session [{session_short_id}]: Session created successfully, training in progress")
        
        return jsonify({
            'sessionId': session_id,
            'status': 'initializing',
            'recordCount': len(data_d)
        })
        
    except Exception as e:
        logger.error(f"💥 Error creating session [{session_short_id}]: {str(e)}")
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
        'recordCount': session.get('record_count', 0),
        'pairsGenerated': session.get('pairs_generated', 0),
        'labeledPairs': session.get('labeled_pairs', 0)
    })

@app.route('/api/pair', methods=['GET'])
def get_pair():
    session_id = request.args.get('sessionId')
    session_short_id = session_id[:8] if session_id else 'unknown'
    
    if not session_id or session_id not in SESSIONS:
        logger.error(f"🚫 Invalid session ID: [{session_short_id}]")
        return jsonify({'error': 'Invalid session ID'}), 400

    session = SESSIONS[session_id]
    
    # Check if session is ready
    if session.get('status') != 'ready':
        logger.warning(f"⏳ Session [{session_short_id}] not ready, status: {session.get('status')}")
        return jsonify({'error': 'Session not ready', 'status': session.get('status')}), 400
    
    deduper = session.get('deduper')
    if not deduper:
        logger.error(f"🚫 Session [{session_short_id}]: No deduper found")
        return jsonify({'error': 'Deduper not initialized'}), 400

    remaining_pairs = len(session['unlabeled'])
    logger.info(f"🔍 Session [{session_short_id}]: Requesting next pair ({remaining_pairs} remaining)")

    if not session['unlabeled']:
        try:
            logger.info(f"🔄 Session [{session_short_id}]: Buffer empty, generating new uncertain pairs")
            start_time = time.time()
            session['unlabeled'] = list(deduper.uncertain_pairs())
            end_time = time.time()
            logger.info(f"📊 Session [{session_short_id}]: Generated {len(session['unlabeled'])} new pairs in {end_time - start_time:.2f}s")
        except Exception as e:
            logger.error(f"❌ Session [{session_short_id}]: Error getting uncertain pairs: {str(e)}")
            return jsonify({'pair': None, 'isFinished': True})

    try:
        record_pair = session['unlabeled'].pop()
        session['current_pair'] = record_pair
        
        id1 = record_pair[0].get('Id', 'unknown')
        id2 = record_pair[1].get('Id', 'unknown')
        remaining = len(session['unlabeled'])
        
        logger.info(f"📋 Session [{session_short_id}]: Serving pair IDs [{id1}] ↔ [{id2}] ({remaining} pairs remaining)")
        return jsonify({'pair': record_pair, 'isFinished': False, 'remaining': remaining})
    except IndexError:
        logger.info(f"🏁 Session [{session_short_id}]: No more pairs available - labeling complete!")
        return jsonify({'pair': None, 'isFinished': True})

@app.route('/api/mark', methods=['POST'])
def mark_pair():
    payload = request.get_json()
    session_id = payload.get('sessionId')
    label = payload.get('label')
    session_short_id = session_id[:8] if session_id else 'unknown'

    if not session_id or session_id not in SESSIONS:
        logger.error(f"🚫 Invalid session ID: [{session_short_id}]")
        return jsonify({'error': 'Invalid session ID'}), 400
    if label not in ['match', 'distinct', 'unsure']:
        logger.error(f"❌ Invalid label: {label}")
        return jsonify({'error': 'Invalid label'}), 400

    session = SESSIONS[session_id]
    deduper = session.get('deduper')
    record_pair = session.get('current_pair')

    if not record_pair:
        logger.error(f"🚫 Session [{session_short_id}]: No pair to mark")
        return jsonify({'error': 'No pair to mark'}), 400

    # Get pair IDs for logging
    id1 = record_pair[0].get('Id', 'unknown')
    id2 = record_pair[1].get('Id', 'unknown')
    
    # Emoji for different labels
    label_emoji = {'match': '✅', 'distinct': '❌', 'unsure': '❓'}
    emoji = label_emoji.get(label, '❓')
    
    logger.info(f"{emoji} Session [{session_short_id}]: Marking pair [{id1}] ↔ [{id2}] as '{label}'")

    labeled_pair = {'match': [], 'distinct': []}
    if label == 'match':
        labeled_pair['match'].append(record_pair)
        session['matches_found'] = session.get('matches_found', 0) + 1
    elif label == 'distinct':
        labeled_pair['distinct'].append(record_pair)
        session['distincts_found'] = session.get('distincts_found', 0) + 1

    if label != 'unsure':
        try:
            start_time = time.time()
            deduper.mark_pairs(labeled_pair)
            end_time = time.time()
            logger.info(f"💾 Session [{session_short_id}]: Pair marked successfully in {end_time - start_time:.3f}s")
        except Exception as e:
            logger.error(f"💥 Session [{session_short_id}]: Error marking pair: {str(e)}")
            return jsonify({'error': f'Error marking pair: {str(e)}'}), 500

    # Update session stats
    session['labeled_pairs'] = session.get('labeled_pairs', 0) + 1
    session['current_pair'] = None
    
    total_labeled = session['labeled_pairs']
    matches = session.get('matches_found', 0)
    distincts = session.get('distincts_found', 0)
    
    logger.info(f"📊 Session [{session_short_id}]: Progress - {total_labeled} total, {matches} matches, {distincts} distincts")
    
    return jsonify({
        'status': 'success',
        'stats': {
            'totalLabeled': total_labeled,
            'matches': matches,
            'distincts': distincts
        }
    })

@app.route('/api/train', methods=['POST'])
def train_model():
    payload = request.get_json()
    session_id = payload.get('sessionId')
    session_short_id = session_id[:8] if session_id else 'unknown'
    
    if not session_id or session_id not in SESSIONS:
        return jsonify({'error': 'Invalid session ID'}), 400

    logger.info(f"🧠 Session [{session_short_id}]: Starting final model training")
    
    try:
        deduper = SESSIONS[session_id]['deduper']
        start_time = time.time()
        deduper.train()
        end_time = time.time()
        
        training_time = end_time - start_time
        logger.info(f"🎓 Session [{session_short_id}]: Model training completed in {training_time:.2f}s")
        return jsonify({'status': 'training complete', 'trainingTime': training_time})
        
    except Exception as e:
        logger.error(f"💥 Session [{session_short_id}]: Error during training: {str(e)}")
        return jsonify({'error': f'Training failed: {str(e)}'}), 500

@app.route('/api/finish', methods=['POST'])
def finish_session():
    payload = request.get_json()
    session_id = payload.get('sessionId')
    session_short_id = session_id[:8] if session_id else 'unknown'
    
    if not session_id or session_id not in SESSIONS:
        return jsonify({'error': 'Invalid session ID'}), 400

    logger.info(f"💾 Session [{session_short_id}]: Finishing session and saving model files")
    
    try:
        session = SESSIONS[session_id]
        deduper = session['deduper']

        settings_file = f'models/{session_short_id}_learned_settings'
        training_file = f'models/{session_short_id}_training.json'
        
        # Create models directory if it doesn't exist
        os.makedirs('models', exist_ok=True)

        # Save files
        with open(settings_file, 'wb') as sf:
            deduper.write_settings(sf)
            logger.info(f"💾 Session [{session_short_id}]: Model settings saved to {settings_file}")

        with open(training_file, 'w') as tf:
            deduper.write_training(tf)
            logger.info(f"📋 Session [{session_short_id}]: Training data saved to {training_file}")

        # Log session summary
        total_records = session.get('record_count', 0)
        total_labeled = session.get('labeled_pairs', 0)
        matches = session.get('matches_found', 0)
        distincts = session.get('distincts_found', 0)
        prep_time = session.get('preparation_time', 0)
        
        logger.info(f"📊 Session [{session_short_id}] SUMMARY:")
        logger.info(f"   📁 Records processed: {total_records}")
        logger.info(f"   🏷️ Pairs labeled: {total_labeled}")
        logger.info(f"   ✅ Matches found: {matches}")
        logger.info(f"   ❌ Distincts found: {distincts}")
        logger.info(f"   ⏱️ Preparation time: {prep_time:.2f}s")

        # Clean up session
        del SESSIONS[session_id]
        logger.info(f"🧹 Session [{session_short_id}]: Session cleaned up successfully")

        return jsonify({
            'status': 'session finished',
            'settingsFile': settings_file,
            'trainingFile': training_file,
            'summary': {
                'recordsProcessed': total_records,
                'pairsLabeled': total_labeled,
                'matchesFound': matches,
                'distinctsFound': distincts,
                'preparationTime': prep_time
            }
        })
        
    except Exception as e:
        logger.error(f"💥 Session [{session_short_id}]: Error finishing session: {str(e)}")
        return jsonify({'error': f'Error finishing session: {str(e)}'}), 500

if __name__ == '__main__':
    logger.info("🚀 Starting Flask application - Record Deduplication Tool")
    logger.info("🌐 Server will be available at: http://localhost:5000")
    logger.info("📝 Logs will be saved to: dedupe_app.log")
    app.run(debug=True, host='0.0.0.0', port=5000)
