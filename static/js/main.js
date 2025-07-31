document.addEventListener('DOMContentLoaded', () => {
    let sessionId = null;

    const startBtn = document.getElementById('start-btn');
    const labelingControls = document.getElementById('labeling-controls');
    const finishBtn = document.getElementById('finish-btn');
    const labelBtns = document.querySelectorAll('.label-btn');
    const statusMessage = document.getElementById('status-message');
    const record1Elem = document.querySelector('#record-1 pre');
    const record2Elem = document.querySelector('#record-2 pre');

    // Function to fetch the next pair from the API
    async function fetchNextPair() {
        if (!sessionId) return;
        statusMessage.textContent = 'Fetching next pair...';
        const response = await fetch(`/api/pair?sessionId=${sessionId}`);
        const data = await response.json();

        if (data.isFinished) {
            statusMessage.textContent = 'No more pairs to label. You can now finish and train.';
            record1Elem.textContent = '';
            record2Elem.textContent = '';
            labelingControls.style.display = 'block'; // Keep controls visible for finishing
            document.querySelectorAll('.label-btn').forEach(b => b.disabled = true);
        } else {
            // Corresponds to the _print() calls in console_label
            record1Elem.textContent = JSON.stringify(data.pair, null, 2);
            record2Elem.textContent = JSON.stringify(data.pair, null, 2);
            statusMessage.textContent = 'Please label the pair below.';
        }
    }

    // Function to mark a pair
    async function markPair(label) {
        if (!sessionId) return;
        statusMessage.textContent = 'Submitting label...';
        await fetch('/api/mark', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ sessionId, label })
        });
        // After marking, fetch the next pair to continue the loop
        fetchNextPair();
    }

    // Event listener for the "Start" button
    startBtn.addEventListener('click', async () => {
        statusMessage.textContent = 'Starting new session...';
        const response = await fetch('/api/session', { method: 'POST' });
        const data = await response.json();
        sessionId = data.sessionId;

        startBtn.style.display = 'none';
        labelingControls.style.display = 'block';
        fetchNextPair();
    });

    // Event listeners for the labeling buttons
    labelBtns.forEach(button => {
        button.addEventListener('click', () => {
            const label = button.getAttribute('data-label');
            markPair(label);
        });
    });

    // Event listener for the "Finish" button
    finishBtn.addEventListener('click', async () => {
        if (!sessionId) return;
        statusMessage.textContent = 'Training model... This may take a moment.';
        await fetch('/api/train', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ sessionId })
        });

        statusMessage.textContent = 'Saving settings and finishing session...';
        const response = await fetch('/api/finish', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ sessionId })
        });
        const data = await response.json();
        
        statusMessage.textContent = `Session complete! Settings saved to ${data.settingsFile}, training data to ${data.trainingFile}.`;
        labelingControls.style.display = 'none';
        startBtn.style.display = 'block';
        sessionId = null;
    });
});
