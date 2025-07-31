cat > README.md << EOF
# Dedupe Active Learning UI

A web-based interface for training record deduplication models using the [dedupe](https://github.com/dedupeio/dedupe) library.

## Features

- 🎯 Interactive record pair labeling interface
- 🧠 Machine learning model training with active learning
- 📊 Real-time progress tracking with detailed logging
- 🎨 Professional UI with visual comparison highlighting
- ⚡ Asynchronous processing for large datasets
- 💾 Model persistence and export

## Installation

1. Clone the repository:
\`\`\`bash
git clone https://github.com/dezow/dedupe-active-learning-ui.git
cd dedupe-active-learning-ui
\`\`\`

2. Install dependencies:
\`\`\`bash
pip install -r requirements.txt
\`\`\`

3. Prepare your data:
   - Place your CSV file in the \`data/\` directory
   - Update the file path in \`app.py\` (line 174)

## Usage

1. Start the application:
\`\`\`bash
python app.py
\`\`\`

2. Open your browser and navigate to \`http://localhost:5000\`

3. Click "Start New Session" to begin the deduplication process

4. Label record pairs as "Match", "Different", or "Unsure"

5. When satisfied with training, click "Finish & Train Model"

## CSV Format

Your input CSV should have an \`Id\` column and the fields you want to deduplicate:

\`\`\`csv
Id,Site name,Address,Zip,Phone,Program Name,Agency,Director,Email Address
1,Acme Corp,123 Main St,12345,555-1234,Program A,Agency 1,John Doe,john@acme.com
...
\`\`\`

## Configuration

Modify the field definitions in \`app.py\` to match your CSV columns:

\`\`\`python
fields = [
    dedupe.variables.String('Site name'),
    dedupe.variables.String('Address'),
    dedupe.variables.Exact('Zip', has_missing=True),
    # ... add your fields
]
\`\`\`

## Output

The application generates:
- \`models/{session}_learned_settings\`: Trained model settings
- \`models/{session}_training.json\`: Training data for future use
- \`dedupe_app.log\`: Detailed application logs

## Technologies

- **Backend**: Flask, Python
- **ML**: dedupe library
- **Frontend**: HTML, CSS, JavaScript, jQuery
- **Logging**: Enhanced logging with emojis and progress tracking

## License

MIT License
EOF
