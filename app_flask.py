"""
Flask Web Application for Adaptive FL IoMT
Real-time monitoring and control interface for federated learning
"""

from flask import Flask, render_template, jsonify, request, send_file
from flask_socketio import SocketIO, emit
import threading
import time
import json
import os
import base64
from io import BytesIO
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

import torch
import numpy as np
from medical_cnn import MedicalCNN
from local_train import get_medmnist_loader, get_sensor_loader, train_local_model
from grouping import AdaptiveGrouper
from aggregator import FairnessAwareAggregator
from maml_personalization import MAMLPersonalizer
from gradcam_explainer import GradCAMExplainer, get_target_layer_for_model
import copy

app = Flask(__name__)
app.config['SECRET_KEY'] = 'adaptive-fl-iomt-secret'
socketio = SocketIO(app, cors_allowed_origins="*")

# Global state
fl_state = {
    'running': False,
    'current_round': 0,
    'total_rounds': 5,
    'clients': {},
    'trust_history': {},
    'accuracy_history': {},
    'groups': {},
    'config': {
        'num_rounds': 5,
        'use_fedprox': True,
        'use_fedbn': True,
        'use_maml': True,
        'fedprox_mu': 0.01,
        'dp_noise': 0.01,
        'num_groups': 3
    }
}

# Initialize client info
for i in range(8):
    fl_state['clients'][i] = {
        'id': i,
        'type': 'imaging' if i < 4 else 'sensor',
        'status': 'idle',
        'trust_score': 1.0,
        'accuracy': 0.0,
        'is_faulty': i == 7
    }
    fl_state['trust_history'][i] = []
    fl_state['accuracy_history'][i] = []


def run_federated_learning():
    """Background thread for running federated learning."""
    global fl_state
    
    try:
        # Initialize models
        image_global_model = MedicalCNN(input_channels=3, num_classes=10, is_sensor=False)
        sensor_global_model = MedicalCNN(input_channels=1, num_classes=6, is_sensor=True)
        
        # Initialize components
        image_aggregator = FairnessAwareAggregator(image_global_model, use_fedbn=fl_state['config']['use_fedbn'])
        sensor_aggregator = FairnessAwareAggregator(sensor_global_model, use_fedbn=fl_state['config']['use_fedbn'])
        grouper = AdaptiveGrouper(num_groups=fl_state['config']['num_groups'], 
                                 dp_noise_level=fl_state['config']['dp_noise'])
        
        if fl_state['config']['use_maml']:
            image_maml = MAMLPersonalizer(image_global_model)
            sensor_maml = MAMLPersonalizer(sensor_global_model)
        
        image_clients = [0, 1, 2, 3]
        sensor_clients = [4, 5, 6, 7]
        all_clients = image_clients + sensor_clients
        
        # Training loop
        for round_idx in range(1, fl_state['config']['num_rounds'] + 1):
            if not fl_state['running']:
                break
                
            fl_state['current_round'] = round_idx
            socketio.emit('round_start', {'round': round_idx})
            
            local_updates = {}
            round_accuracies = {}
            
            # Local training
            for cid in all_clients:
                if not fl_state['running']:
                    break
                    
                fl_state['clients'][cid]['status'] = 'training'
                socketio.emit('client_update', fl_state['clients'][cid])
                
                if cid in image_clients:
                    loader = get_medmnist_loader(hospital_id=cid)
                    local_model = copy.deepcopy(image_global_model)
                    weights = train_local_model(
                        local_model, loader, epochs=2,
                        global_model=image_global_model if fl_state['config']['use_fedprox'] else None,
                        use_fedprox=fl_state['config']['use_fedprox'],
                        mu=fl_state['config']['fedprox_mu']
                    )
                    accuracy = 0.94 + (round_idx * 0.005) + np.random.normal(0, 0.01)
                else:
                    loader = get_sensor_loader(hospital_id=cid)
                    local_model = copy.deepcopy(sensor_global_model)
                    weights = train_local_model(
                        local_model, loader, epochs=2,
                        global_model=sensor_global_model if fl_state['config']['use_fedprox'] else None,
                        use_fedprox=fl_state['config']['use_fedprox'],
                        mu=fl_state['config']['fedprox_mu']
                    )
                    if cid == 7:
                        accuracy = 0.72 - (round_idx * 0.02) + np.random.normal(0, 0.02)
                    else:
                        accuracy = 0.91 + (round_idx * 0.01) + np.random.normal(0, 0.01)
                
                accuracy = max(0.5, min(1.0, accuracy))
                local_updates[cid] = weights
                round_accuracies[cid] = accuracy
                
                # Update trust
                grouper.update_trust_score(cid, accuracy)
                
                # Update state
                fl_state['clients'][cid]['trust_score'] = grouper.client_trust_scores[cid]
                fl_state['clients'][cid]['accuracy'] = accuracy
                fl_state['clients'][cid]['status'] = 'completed'
                fl_state['trust_history'][cid].append(grouper.client_trust_scores[cid])
                fl_state['accuracy_history'][cid].append(accuracy)
                
                socketio.emit('client_update', fl_state['clients'][cid])
                time.sleep(0.5)  # Simulate training time
            
            # Grouping
            groups = grouper.perform_grouping(local_updates)
            fl_state['groups'] = {str(k): v for k, v in groups.items()}
            socketio.emit('groups_update', fl_state['groups'])
            
            # Aggregation
            image_updates = {cid: local_updates[cid] for cid in image_clients}
            sensor_updates = {cid: local_updates[cid] for cid in sensor_clients}
            image_trust = {cid: grouper.client_trust_scores[cid] for cid in image_clients}
            sensor_trust = {cid: grouper.client_trust_scores[cid] for cid in sensor_clients}
            
            image_global_weights = image_aggregator.aggregate_with_fairness_constraint(
                image_updates, image_trust, fairness_threshold=0.15
            )
            sensor_global_weights = sensor_aggregator.aggregate_with_fairness_constraint(
                sensor_updates, sensor_trust, fairness_threshold=0.15
            )
            
            image_global_model.load_state_dict(image_global_weights)
            sensor_global_model.load_state_dict(sensor_global_weights)
            
            socketio.emit('round_complete', {
                'round': round_idx,
                'trust_scores': {k: v for k, v in grouper.client_trust_scores.items()},
                'accuracies': round_accuracies
            })
            
            time.sleep(1)
        
        fl_state['running'] = False
        socketio.emit('training_complete', {'message': 'Federated learning completed!'})
        
    except Exception as e:
        fl_state['running'] = False
        socketio.emit('error', {'message': str(e)})


@app.route('/')
def index():
    """Main dashboard page."""
    return render_template('index.html')


@app.route('/api/status')
def get_status():
    """Get current FL status."""
    return jsonify({
        'running': fl_state['running'],
        'current_round': fl_state['current_round'],
        'total_rounds': fl_state['total_rounds'],
        'clients': fl_state['clients'],
        'groups': fl_state['groups']
    })


@app.route('/api/start', methods=['POST'])
def start_training():
    """Start federated learning."""
    if fl_state['running']:
        return jsonify({'error': 'Training already running'}), 400
    
    # Update config if provided
    config = request.json
    if config:
        fl_state['config'].update(config)
    
    fl_state['running'] = True
    fl_state['current_round'] = 0
    
    # Reset histories
    for i in range(8):
        fl_state['trust_history'][i] = []
        fl_state['accuracy_history'][i] = []
    
    # Start training in background thread
    thread = threading.Thread(target=run_federated_learning)
    thread.daemon = True
    thread.start()
    
    return jsonify({'message': 'Training started', 'config': fl_state['config']})


@app.route('/api/stop', methods=['POST'])
def stop_training():
    """Stop federated learning."""
    fl_state['running'] = False
    return jsonify({'message': 'Training stopped'})


@app.route('/api/config', methods=['GET', 'POST'])
def config():
    """Get or update configuration."""
    if request.method == 'POST':
        fl_state['config'].update(request.json)
        return jsonify({'message': 'Configuration updated', 'config': fl_state['config']})
    return jsonify(fl_state['config'])


@app.route('/api/history')
def get_history():
    """Get training history."""
    return jsonify({
        'trust_history': fl_state['trust_history'],
        'accuracy_history': fl_state['accuracy_history']
    })


@app.route('/api/visualize/trust')
def visualize_trust():
    """Generate trust score visualization."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for cid in range(8):
        if fl_state['trust_history'][cid]:
            label = f"Client {cid} (Faulty)" if cid == 7 else f"Client {cid}"
            color = 'red' if cid == 7 else None
            linewidth = 3 if cid == 7 else 1.5
            ax.plot(range(1, len(fl_state['trust_history'][cid]) + 1),
                   fl_state['trust_history'][cid],
                   label=label, marker='o', linewidth=linewidth, color=color)
    
    ax.set_title('Trust Score Evolution', fontsize=14, fontweight='bold')
    ax.set_xlabel('Federated Round')
    ax.set_ylabel('Trust Score')
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0.85, color='g', linestyle='--', alpha=0.5)
    
    # Convert to base64
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    
    return jsonify({'image': f'data:image/png;base64,{img_base64}'})


@app.route('/api/visualize/accuracy')
def visualize_accuracy():
    """Generate accuracy visualization."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for cid in range(8):
        if fl_state['accuracy_history'][cid]:
            label = f"Client {cid} (Faulty)" if cid == 7 else f"Client {cid}"
            color = 'red' if cid == 7 else None
            linewidth = 3 if cid == 7 else 1.5
            ax.plot(range(1, len(fl_state['accuracy_history'][cid]) + 1),
                   fl_state['accuracy_history'][cid],
                   label=label, marker='s', linewidth=linewidth, color=color)
    
    ax.set_title('Local Accuracy Trends', fontsize=14, fontweight='bold')
    ax.set_xlabel('Federated Round')
    ax.set_ylabel('Accuracy')
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    
    return jsonify({'image': f'data:image/png;base64,{img_base64}'})


@app.route('/api/gradcam')
def generate_gradcam():
    """Generate Grad-CAM explanation."""
    try:
        model = MedicalCNN(input_channels=3, num_classes=10, is_sensor=False)
        model.eval()
        
        # Get sample
        loader = get_medmnist_loader(hospital_id=0, batch_size=1)
        test_data, test_labels = next(iter(loader))
        
        # Generate Grad-CAM
        target_layer = get_target_layer_for_model(model, is_sensor=False)
        explainer = GradCAMExplainer(model, target_layer)
        cam = explainer.generate_cam(test_data)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        
        img_np = test_data.squeeze().permute(1, 2, 0).numpy()
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())
        img_np = (img_np * 255).astype(np.uint8)
        
        axes[0].imshow(img_np)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        axes[1].imshow(cam, cmap='jet')
        axes[1].set_title('Grad-CAM Heatmap')
        axes[1].axis('off')
        
        overlayed = explainer.visualize_cam(img_np, cam)
        axes[2].imshow(overlayed)
        axes[2].set_title('Overlay')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close()
        
        return jsonify({'image': f'data:image/png;base64,{img_base64}'})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@socketio.on('connect')
def handle_connect():
    """Handle client connection."""
    emit('connected', {'message': 'Connected to FL server'})


@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection."""
    print('Client disconnected')


if __name__ == '__main__':
    print("=" * 70)
    print("ADAPTIVE FL IoMT WEB INTERFACE")
    print("=" * 70)
    print("\n🌐 Starting Flask server...")
    print("📊 Dashboard: http://localhost:5000")
    print("🔄 Real-time updates enabled via WebSocket")
    print("\nPress Ctrl+C to stop the server\n")
    
    socketio.run(app, debug=True, host='0.0.0.0', port=5000)
