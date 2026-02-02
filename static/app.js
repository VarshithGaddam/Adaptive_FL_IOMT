// WebSocket connection
const socket = io();

// Charts
let trustChart = null;
let accuracyChart = null;
let trustDistributionChart = null;
let modalityComparisonChart = null;
let trustHeatmapChart = null;

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    initializeCharts();
    loadClientStatus();
    setupSocketListeners();
    
    // Initialize comparison charts only when Comparison tab is clicked
    document.querySelector('a[href="#comparison-tab"]').addEventListener('shown.bs.tab', function() {
        if (!trustDistributionChart || !modalityComparisonChart) {
            initializeComparisonCharts();
        }
    });
});

// Initialize charts
function initializeCharts() {
    // Trust Score Chart
    const trustCtx = document.getElementById('trust-chart').getContext('2d');
    trustChart = new Chart(trustCtx, {
        type: 'line',
        data: {
            labels: [],
            datasets: []
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                title: {
                    display: false
                },
                legend: {
                    display: true,
                    position: 'right'
                }
            },
            scales: {
                y: {
                    beginAtZero: false,
                    min: 0.5,
                    max: 1.0,
                    title: {
                        display: true,
                        text: 'Trust Score'
                    }
                },
                x: {
                    title: {
                        display: true,
                        text: 'Round'
                    }
                }
            }
        }
    });

    // Accuracy Chart
    const accCtx = document.getElementById('accuracy-chart').getContext('2d');
    accuracyChart = new Chart(accCtx, {
        type: 'line',
        data: {
            labels: [],
            datasets: []
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    display: true,
                    position: 'right'
                }
            },
            scales: {
                y: {
                    beginAtZero: false,
                    min: 0.5,
                    max: 1.0,
                    title: {
                        display: true,
                        text: 'Accuracy'
                    }
                },
                x: {
                    title: {
                        display: true,
                        text: 'Round'
                    }
                }
            }
        }
    });
}

// Setup WebSocket listeners
function setupSocketListeners() {
    socket.on('connected', (data) => {
        addLog('Connected to server', 'success');
    });

    socket.on('round_start', (data) => {
        document.getElementById('current-round').textContent = data.round;
        addLog(`Round ${data.round} started`, 'info');
        updateStatusBadge('running');
    });

    socket.on('client_update', (client) => {
        updateClientCard(client);
        if (client.status === 'completed') {
            addLog(`Client ${client.id} completed training (Trust: ${client.trust_score.toFixed(4)}, Acc: ${client.accuracy.toFixed(4)})`, 'info');
        }
    });

    socket.on('groups_update', (groups) => {
        updateGroupsDisplay(groups);
        addLog('Adaptive grouping completed', 'info');
    });

    socket.on('round_complete', (data) => {
        addLog(`Round ${data.round} completed`, 'success');
        refreshCharts();
        updateMetrics();
        updateSummaryTab();
    });

    socket.on('training_complete', (data) => {
        addLog(data.message, 'success');
        updateStatusBadge('idle');
        document.getElementById('start-btn').disabled = false;
        document.getElementById('stop-btn').disabled = true;
    });

    socket.on('error', (data) => {
        addLog(`Error: ${data.message}`, 'danger');
        updateStatusBadge('error');
    });
}

// Start training
function startTraining() {
    const config = {
        num_rounds: parseInt(document.getElementById('num-rounds').value),
        use_fedprox: document.getElementById('use-fedprox').checked,
        use_fedbn: document.getElementById('use-fedbn').checked,
        use_maml: document.getElementById('use-maml').checked,
        fedprox_mu: parseFloat(document.getElementById('fedprox-mu').value),
        dp_noise: parseFloat(document.getElementById('dp-noise').value)
    };

    fetch('/api/start', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(config)
    })
    .then(response => response.json())
    .then(data => {
        addLog('Training started with configuration', 'success');
        document.getElementById('start-btn').disabled = true;
        document.getElementById('stop-btn').disabled = false;
        document.getElementById('total-rounds').textContent = config.num_rounds;
        updateStatusBadge('running');
    })
    .catch(error => {
        addLog('Failed to start training: ' + error, 'danger');
    });
}

// Stop training
function stopTraining() {
    fetch('/api/stop', {method: 'POST'})
    .then(response => response.json())
    .then(data => {
        addLog(data.message, 'warning');
        document.getElementById('start-btn').disabled = false;
        document.getElementById('stop-btn').disabled = true;
        updateStatusBadge('idle');
    });
}

// Load client status
function loadClientStatus() {
    const container = document.getElementById('client-status');
    container.innerHTML = '';
    
    for (let i = 0; i < 8; i++) {
        const clientCard = document.createElement('div');
        clientCard.className = 'client-card mb-2 p-2 border rounded';
        clientCard.id = `client-${i}`;
        clientCard.innerHTML = `
            <div class="d-flex justify-content-between align-items-center">
                <div>
                    <strong>Client ${i}</strong>
                    <span class="badge bg-${i < 4 ? 'primary' : 'info'} ms-1">${i < 4 ? 'Imaging' : 'Sensor'}</span>
                    ${i === 7 ? '<span class="badge bg-warning ms-1">Faulty</span>' : ''}
                </div>
                <span class="badge bg-secondary client-status-badge">Idle</span>
            </div>
            <div class="small mt-1">
                <div>Trust: <span class="client-trust">1.000</span></div>
                <div>Accuracy: <span class="client-accuracy">0.000</span></div>
            </div>
        `;
        container.appendChild(clientCard);
    }
}

// Update client card
function updateClientCard(client) {
    const card = document.getElementById(`client-${client.id}`);
    if (!card) return;
    
    const statusBadge = card.querySelector('.client-status-badge');
    const trustSpan = card.querySelector('.client-trust');
    const accSpan = card.querySelector('.client-accuracy');
    
    // Update status
    statusBadge.textContent = client.status.charAt(0).toUpperCase() + client.status.slice(1);
    statusBadge.className = 'badge bg-' + (
        client.status === 'training' ? 'warning' :
        client.status === 'completed' ? 'success' : 'secondary'
    ) + ' client-status-badge';
    
    // Update metrics
    trustSpan.textContent = client.trust_score.toFixed(3);
    accSpan.textContent = client.accuracy.toFixed(3);
    
    // Highlight low trust
    if (client.trust_score < 0.80) {
        card.style.borderColor = '#dc3545';
        card.style.backgroundColor = '#fff5f5';
    } else if (client.trust_score < 0.85) {
        card.style.borderColor = '#ffc107';
        card.style.backgroundColor = '#fffbf0';
    } else {
        card.style.borderColor = '#dee2e6';
        card.style.backgroundColor = 'white';
    }
}

// Update status badge
function updateStatusBadge(status) {
    const badge = document.getElementById('status-badge');
    const icons = {
        'idle': '<i class="fas fa-circle text-secondary"></i> Idle',
        'running': '<i class="fas fa-circle text-success"></i> Running',
        'error': '<i class="fas fa-circle text-danger"></i> Error'
    };
    badge.innerHTML = icons[status] || icons['idle'];
}

// Refresh charts
function refreshCharts() {
    fetch('/api/history')
    .then(response => response.json())
    .then(data => {
        updateTrustChart(data.trust_history);
        updateAccuracyChart(data.accuracy_history);
    });
}

// Update trust chart
function updateTrustChart(history) {
    const maxLength = Math.max(...Object.values(history).map(h => h.length));
    if (maxLength === 0) return;
    
    trustChart.data.labels = Array.from({length: maxLength}, (_, i) => i + 1);
    trustChart.data.datasets = [];
    
    for (let clientId = 0; clientId < 8; clientId++) {
        if (history[clientId] && history[clientId].length > 0) {
            trustChart.data.datasets.push({
                label: `Client ${clientId}${clientId === 7 ? ' (Faulty)' : ''}`,
                data: history[clientId],
                borderColor: clientId === 7 ? '#dc3545' : `hsl(${clientId * 45}, 70%, 50%)`,
                borderWidth: clientId === 7 ? 3 : 2,
                tension: 0.1,
                pointRadius: 3
            });
        }
    }
    
    trustChart.update();
}

// Update accuracy chart
function updateAccuracyChart(history) {
    const maxLength = Math.max(...Object.values(history).map(h => h.length));
    if (maxLength === 0) return;
    
    accuracyChart.data.labels = Array.from({length: maxLength}, (_, i) => i + 1);
    accuracyChart.data.datasets = [];
    
    for (let clientId = 0; clientId < 8; clientId++) {
        if (history[clientId] && history[clientId].length > 0) {
            accuracyChart.data.datasets.push({
                label: `Client ${clientId}${clientId === 7 ? ' (Faulty)' : ''}`,
                data: history[clientId],
                borderColor: clientId === 7 ? '#dc3545' : `hsl(${clientId * 45}, 70%, 50%)`,
                borderWidth: clientId === 7 ? 3 : 2,
                tension: 0.1,
                pointRadius: 3
            });
        }
    }
    
    accuracyChart.update();
}

// Refresh trust chart button
function refreshTrustChart() {
    fetch('/api/visualize/trust')
    .then(response => response.json())
    .then(data => {
        const container = document.getElementById('trust-chart-container');
        container.innerHTML = `<img src="${data.image}" class="img-fluid" alt="Trust Score Evolution">`;
    });
}

// Refresh accuracy chart button
function refreshAccuracyChart() {
    fetch('/api/visualize/accuracy')
    .then(response => response.json())
    .then(data => {
        const container = document.getElementById('accuracy-chart-container');
        container.innerHTML = `<img src="${data.image}" class="img-fluid" alt="Accuracy Trends">`;
    });
}

// Update groups display
function updateGroupsDisplay(groups) {
    const container = document.getElementById('groups-container');
    container.innerHTML = '';
    
    for (const [groupId, members] of Object.entries(groups)) {
        const groupCard = document.createElement('div');
        groupCard.className = 'col-md-4 mb-3';
        groupCard.innerHTML = `
            <div class="card">
                <div class="card-header bg-primary text-white">
                    Group ${groupId}
                </div>
                <div class="card-body">
                    <div class="d-flex flex-wrap gap-2">
                        ${members.map(m => `
                            <span class="badge bg-${m < 4 ? 'primary' : 'info'}">
                                Client ${m}
                            </span>
                        `).join('')}
                    </div>
                </div>
            </div>
        `;
        container.appendChild(groupCard);
    }
}

// Generate Grad-CAM
function generateGradCAM() {
    const container = document.getElementById('gradcam-container');
    container.innerHTML = '<div class="spinner-border text-primary" role="status"><span class="visually-hidden">Loading...</span></div>';
    
    fetch('/api/gradcam')
    .then(response => response.json())
    .then(data => {
        if (data.error) {
            container.innerHTML = `<div class="alert alert-danger">${data.error}</div>`;
        } else {
            container.innerHTML = `<img src="${data.image}" class="img-fluid" alt="Grad-CAM Explanation">`;
        }
    })
    .catch(error => {
        container.innerHTML = `<div class="alert alert-danger">Failed to generate Grad-CAM: ${error}</div>`;
    });
}

// Update metrics
function updateMetrics() {
    fetch('/api/status')
    .then(response => response.json())
    .then(data => {
        let reliable = 0;
        let faulty = 0;
        let totalTrust = 0;
        
        for (const client of Object.values(data.clients)) {
            if (client.trust_score > 0.85) reliable++;
            if (client.trust_score < 0.80) faulty++;  // Changed from 0.75 to 0.80
            totalTrust += client.trust_score;
        }
        
        document.getElementById('reliable-count').textContent = reliable;
        document.getElementById('faulty-count').textContent = faulty;
        document.getElementById('avg-trust').textContent = (totalTrust / 8).toFixed(2);
    });
}

// Add log entry
function addLog(message, type = 'info') {
    const log = document.getElementById('activity-log');
    const timestamp = new Date().toLocaleTimeString();
    const entry = document.createElement('div');
    entry.className = `text-${type}`;
    entry.innerHTML = `<strong>[${timestamp}]</strong> ${message}`;
    log.insertBefore(entry, log.firstChild);
    
    // Keep only last 50 entries
    while (log.children.length > 50) {
        log.removeChild(log.lastChild);
    }
}


// Update summary tab
function updateSummaryTab() {
    fetch('/api/history')
    .then(response => response.json())
    .then(data => {
        const trustHistory = data.trust_history;
        const accuracyHistory = data.accuracy_history;
        
        // Update configuration
        fetch('/api/config')
        .then(response => response.json())
        .then(config => {
            document.getElementById('summary-rounds').textContent = config.num_rounds;
            document.getElementById('summary-fedprox').textContent = config.use_fedprox ? `Enabled (μ=${config.fedprox_mu})` : 'Disabled';
            document.getElementById('summary-fedbn').textContent = config.use_fedbn ? 'Enabled' : 'Disabled';
            document.getElementById('summary-maml').textContent = config.use_maml ? 'Enabled' : 'Disabled';
            document.getElementById('summary-dp').textContent = config.dp_noise;
        });
        
        // Calculate statistics
        let finalTrusts = [];
        let reliable = 0;
        let faulty = 0;
        
        for (let i = 0; i < 8; i++) {
            if (trustHistory[i] && trustHistory[i].length > 0) {
                const finalTrust = trustHistory[i][trustHistory[i].length - 1];
                finalTrusts.push(finalTrust);
                if (finalTrust > 0.85) reliable++;
                if (finalTrust < 0.80) faulty++;
            }
        }
        
        const avgTrust = finalTrusts.reduce((a, b) => a + b, 0) / finalTrusts.length;
        const minTrust = Math.min(...finalTrusts);
        const maxTrust = Math.max(...finalTrusts);
        const stdTrust = Math.sqrt(finalTrusts.reduce((sq, n) => sq + Math.pow(n - avgTrust, 2), 0) / finalTrusts.length);
        
        document.getElementById('summary-reliable').textContent = `${reliable}/8`;
        document.getElementById('summary-faulty').textContent = `${faulty}/8`;
        document.getElementById('summary-avg-trust').textContent = avgTrust.toFixed(4);
        document.getElementById('summary-min-trust').textContent = minTrust.toFixed(4);
        document.getElementById('summary-max-trust').textContent = maxTrust.toFixed(4);
        document.getElementById('summary-std-trust').textContent = stdTrust.toFixed(4);
        
        // Populate table
        const tbody = document.getElementById('summary-table-body');
        tbody.innerHTML = '';
        
        for (let i = 0; i < 8; i++) {
            if (trustHistory[i] && trustHistory[i].length > 0) {
                const initial = trustHistory[i][0];
                const final = trustHistory[i][trustHistory[i].length - 1];
                const change = final - initial;
                const status = final > 0.85 ? '✓ RELIABLE' : final < 0.80 ? '✗ FAULTY' : '⚠ DEGRADED';
                const statusClass = final > 0.85 ? 'text-success' : final < 0.80 ? 'text-danger' : 'text-warning';
                
                const row = document.createElement('tr');
                row.innerHTML = `
                    <td><strong>Client ${i}</strong> ${i === 7 ? '<span class="badge bg-warning">Simulated Faulty</span>' : ''}</td>
                    <td>${i < 4 ? '<span class="badge bg-primary">Imaging</span>' : '<span class="badge bg-info">Sensor</span>'}</td>
                    <td>${initial.toFixed(4)}</td>
                    <td>${final.toFixed(4)}</td>
                    <td class="${change < 0 ? 'text-danger' : 'text-success'}">${change >= 0 ? '+' : ''}${change.toFixed(4)}</td>
                    <td class="${statusClass}"><strong>${status}</strong></td>
                `;
                tbody.appendChild(row);
            }
        }
        
        // Update comparison charts
        updateComparisonCharts(trustHistory, accuracyHistory);
        
        // Update heatmap
        updateTrustHeatmap(trustHistory);
    });
}

// Initialize comparison charts
function initializeComparisonCharts() {
    // Trust Distribution Bar Chart
    const distCanvas = document.getElementById('trust-distribution-chart');
    if (!distCanvas) return; // Exit if canvas doesn't exist yet
    
    const distCtx = distCanvas.getContext('2d');
    trustDistributionChart = new Chart(distCtx, {
        type: 'bar',
        data: {
            labels: ['Client 0', 'Client 1', 'Client 2', 'Client 3', 'Client 4', 'Client 5', 'Client 6', 'Client 7'],
            datasets: [{
                label: 'Final Trust Score',
                data: [0, 0, 0, 0, 0, 0, 0, 0], // Initialize with zeros
                backgroundColor: function(context) {
                    const value = context.parsed ? context.parsed.y : 0;
                    if (value === 0) return '#cccccc'; // Gray for no data
                    return value > 0.85 ? '#28a745' : value < 0.80 ? '#dc3545' : '#ffc107';
                },
                borderColor: '#333',
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            plugins: {
                legend: { display: false }
            },
            scales: {
                y: {
                    beginAtZero: false,
                    min: 0.5,
                    max: 1.0,
                    title: { display: true, text: 'Trust Score' }
                }
            }
        }
    });
    
    // Modality Comparison
    const modalityCanvas = document.getElementById('modality-comparison-chart');
    if (!modalityCanvas) return; // Exit if canvas doesn't exist yet
    
    const modalityCtx = modalityCanvas.getContext('2d');
    modalityComparisonChart = new Chart(modalityCtx, {
        type: 'radar',
        data: {
            labels: ['Avg Trust', 'Avg Accuracy', 'Reliability', 'Consistency'],
            datasets: [
                {
                    label: 'Imaging Clients',
                    data: [0, 0, 0, 0], // Initialize with zeros
                    borderColor: '#007bff',
                    backgroundColor: 'rgba(0, 123, 255, 0.2)'
                },
                {
                    label: 'Sensor Clients',
                    data: [0, 0, 0, 0], // Initialize with zeros
                    borderColor: '#17a2b8',
                    backgroundColor: 'rgba(23, 162, 184, 0.2)'
                }
            ]
        },
        options: {
            responsive: true,
            scales: {
                r: {
                    beginAtZero: true,
                    max: 1.0
                }
            }
        }
    });
}

// Update comparison charts
function updateComparisonCharts(trustHistory, accuracyHistory) {
    // Check if charts exist
    if (!trustDistributionChart || !modalityComparisonChart) {
        console.log('Comparison charts not initialized yet');
        return;
    }
    
    // Update trust distribution
    const finalTrusts = [];
    for (let i = 0; i < 8; i++) {
        if (trustHistory[i] && trustHistory[i].length > 0) {
            finalTrusts.push(trustHistory[i][trustHistory[i].length - 1]);
        } else {
            finalTrusts.push(0);
        }
    }
    
    trustDistributionChart.data.datasets[0].data = finalTrusts;
    trustDistributionChart.update();
    
    // Update modality comparison
    const imagingTrust = finalTrusts.slice(0, 4).reduce((a, b) => a + b, 0) / 4;
    const sensorTrust = finalTrusts.slice(4, 8).reduce((a, b) => a + b, 0) / 4;
    
    let imagingAcc = 0, sensorAcc = 0;
    let imagingCount = 0, sensorCount = 0;
    
    for (let i = 0; i < 4; i++) {
        if (accuracyHistory[i] && accuracyHistory[i].length > 0) {
            imagingAcc += accuracyHistory[i][accuracyHistory[i].length - 1];
            imagingCount++;
        }
    }
    for (let i = 4; i < 8; i++) {
        if (accuracyHistory[i] && accuracyHistory[i].length > 0) {
            sensorAcc += accuracyHistory[i][accuracyHistory[i].length - 1];
            sensorCount++;
        }
    }
    
    imagingAcc = imagingCount > 0 ? imagingAcc / imagingCount : 0;
    sensorAcc = sensorCount > 0 ? sensorAcc / sensorCount : 0;
    
    const imagingReliability = finalTrusts.slice(0, 4).filter(t => t > 0.85).length / 4;
    const sensorReliability = finalTrusts.slice(4, 8).filter(t => t > 0.85).length / 4;
    
    const imagingConsistency = 1 - (Math.max(...finalTrusts.slice(0, 4)) - Math.min(...finalTrusts.slice(0, 4)));
    const sensorConsistency = 1 - (Math.max(...finalTrusts.slice(4, 8)) - Math.min(...finalTrusts.slice(4, 8)));
    
    modalityComparisonChart.data.datasets[0].data = [imagingTrust, imagingAcc, imagingReliability, imagingConsistency];
    modalityComparisonChart.data.datasets[1].data = [sensorTrust, sensorAcc, sensorReliability, sensorConsistency];
    modalityComparisonChart.update();
}

// Export summary
function exportSummary() {
    fetch('/api/history')
    .then(response => response.json())
    .then(data => {
        const summary = {
            timestamp: new Date().toISOString(),
            trust_history: data.trust_history,
            accuracy_history: data.accuracy_history
        };
        
        const blob = new Blob([JSON.stringify(summary, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `fl_summary_${Date.now()}.json`;
        a.click();
        
        addLog('Summary exported successfully', 'success');
    });
}

// Update the setupSocketListeners to include summary updates
const originalRoundComplete = socket.on('round_complete', (data) => {
    addLog(`Round ${data.round} completed`, 'success');
    refreshCharts();
    updateMetrics();
    updateSummaryTab();
});


// Update trust heatmap
function updateTrustHeatmap(trustHistory) {
    const tbody = document.getElementById('heatmap-body');
    if (!tbody) return;
    
    tbody.innerHTML = '';
    
    for (let i = 0; i < 8; i++) {
        const row = document.createElement('tr');
        
        // Client name cell
        const nameCell = document.createElement('td');
        nameCell.innerHTML = `<strong>C${i}</strong>`;
        nameCell.style.backgroundColor = i < 4 ? '#e3f2fd' : '#e0f7fa';
        row.appendChild(nameCell);
        
        // Trust score cells for each round
        const history = trustHistory[i] || [];
        for (let round = 0; round < 5; round++) {
            const cell = document.createElement('td');
            const value = history[round];
            
            if (value !== undefined) {
                cell.textContent = value.toFixed(3);
                
                // Color coding
                if (value > 0.90) {
                    cell.style.backgroundColor = '#28a745';
                    cell.style.color = 'white';
                } else if (value > 0.85) {
                    cell.style.backgroundColor = '#90ee90';
                } else if (value > 0.80) {
                    cell.style.backgroundColor = '#ffc107';
                } else {
                    cell.style.backgroundColor = '#dc3545';
                    cell.style.color = 'white';
                }
            } else {
                cell.textContent = '-';
                cell.style.backgroundColor = '#f8f9fa';
            }
            
            row.appendChild(cell);
        }
        
        tbody.appendChild(row);
    }
}


// Refresh comparison charts manually
function refreshComparisonCharts() {
    fetch('/api/history')
    .then(response => response.json())
    .then(data => {
        updateComparisonCharts(data.trust_history, data.accuracy_history);
        updateTrustHeatmap(data.trust_history);
        addLog('Comparison charts refreshed', 'success');
    })
    .catch(error => {
        addLog('Failed to refresh charts: ' + error, 'danger');
    });
}
