# Flask Web UI Guide

## Overview

A beautiful, real-time web dashboard for monitoring and controlling your Adaptive FL IoMT system.

## Features

### 🎛️ **Training Controls**
- Start/Stop federated learning
- Configure parameters (rounds, FedProx μ, DP noise)
- Toggle features (FedProx, FedBN, MAML)

### 📊 **Real-Time Monitoring**
- Live client status updates
- Trust score evolution charts
- Accuracy trend visualization
- Adaptive group formations

### 👁️ **Explainability**
- Grad-CAM visualizations
- Medical image predictions
- Confidence scores

### 📈 **Metrics Dashboard**
- Total clients (8)
- Reliable clients count
- Faulty clients detection
- Average trust score

### 📝 **Activity Log**
- Real-time event tracking
- Training progress updates
- Error notifications

## Installation

```bash
# Install Flask dependencies
pip install flask flask-cors flask-socketio python-socketio

# Or use requirements.txt (already updated)
pip install -r requirements.txt
```

## Running the Web UI

### Method 1: Direct Run

```bash
python app_flask.py
```

### Method 2: Production Mode

```bash
# Using Gunicorn (recommended for production)
pip install gunicorn eventlet
gunicorn --worker-class eventlet -w 1 --bind 0.0.0.0:5000 app_flask:app
```

## Access the Dashboard

Open your browser and navigate to:

```
http://localhost:5000
```

Or from another device on the same network:

```
http://YOUR_IP_ADDRESS:5000
```

## Usage Guide

### 1. **Configure Training**

In the left sidebar:
- Set number of rounds (1-20)
- Adjust FedProx μ (proximal term)
- Set DP noise level
- Enable/disable features

### 2. **Start Training**

Click the green **"Start Training"** button

Watch real-time updates:
- Client status changes
- Trust scores update
- Activity log entries
- Round progress

### 3. **Monitor Progress**

**Trust Scores Tab:**
- View trust evolution over rounds
- Identify faulty clients (red line)
- Track reliable clients

**Accuracy Tab:**
- Monitor local accuracy trends
- Compare imaging vs sensor clients
- Detect performance degradation

**Groups Tab:**
- See adaptive grouping results
- Understand client clustering
- Verify differential privacy

**Explainability Tab:**
- Generate Grad-CAM visualizations
- Understand model decisions
- Build trust in predictions

### 4. **Stop Training**

Click the red **"Stop Training"** button to halt execution

## Dashboard Components

### Header Bar
- System status indicator
- Current round / Total rounds
- Real-time connection status

### Control Panel (Left Sidebar)
- Training controls
- Configuration options
- Client status cards

### Main Content Area
- Metrics cards (top)
- Tabbed visualizations
- Activity log (bottom)

### Client Status Cards

Each card shows:
- Client ID and type (Imaging/Sensor)
- Current status (Idle/Training/Completed)
- Trust score (0-1)
- Accuracy (0-1)
- Visual indicators for faulty clients

## Real-Time Features

### WebSocket Updates

The dashboard uses WebSocket (Socket.IO) for real-time communication:

- **Instant updates** - No page refresh needed
- **Live charts** - Charts update automatically
- **Status changes** - Client cards update in real-time
- **Activity log** - New events appear immediately

### Auto-Refresh

Charts can be manually refreshed using the refresh buttons, or they update automatically after each round.

## API Endpoints

The Flask app exposes several REST APIs:

### GET Endpoints

```
GET /                          - Main dashboard
GET /api/status               - Current FL status
GET /api/config               - Current configuration
GET /api/history              - Training history
GET /api/visualize/trust      - Trust score plot (base64)
GET /api/visualize/accuracy   - Accuracy plot (base64)
GET /api/gradcam              - Grad-CAM visualization
```

### POST Endpoints

```
POST /api/start               - Start training
POST /api/stop                - Stop training
POST /api/config              - Update configuration
```

## Configuration Options

### Training Parameters

| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| num_rounds | 5 | 1-20 | Number of federated rounds |
| fedprox_mu | 0.01 | 0-1 | Proximal term coefficient |
| dp_noise | 0.01 | 0-1 | Differential privacy noise |
| num_groups | 3 | 2-5 | Number of client groups |

### Feature Toggles

- **FedProx**: Heterogeneous data handling
- **FedBN**: Local batch normalization
- **MAML**: Meta-learning personalization

## Troubleshooting

### Port Already in Use

```bash
# Change port in app_flask.py (last line)
socketio.run(app, debug=True, host='0.0.0.0', port=5001)
```

### WebSocket Connection Failed

- Check firewall settings
- Ensure port 5000 is open
- Try disabling antivirus temporarily

### Charts Not Updating

- Click the refresh button
- Check browser console for errors
- Ensure JavaScript is enabled

### Slow Performance

- Reduce number of rounds
- Close other browser tabs
- Use Chrome/Firefox for best performance

## Browser Compatibility

✅ **Recommended:**
- Chrome 90+
- Firefox 88+
- Edge 90+

⚠️ **Limited Support:**
- Safari 14+
- Opera 76+

## Mobile Support

The dashboard is responsive and works on mobile devices:
- Tablets: Full functionality
- Phones: Optimized layout with scrolling

## Security Notes

### Development Mode

The current setup is for **development only**:
- Debug mode enabled
- No authentication
- CORS allows all origins

### Production Deployment

For production, add:
- User authentication
- HTTPS/SSL certificates
- CORS restrictions
- Rate limiting
- Session management

## Advanced Usage

### Custom Visualizations

Add your own plots by:
1. Creating endpoint in `app_flask.py`
2. Adding tab in `templates/index.html`
3. Implementing JavaScript in `static/app.js`

### Export Results

Results are automatically saved as PNG files:
- `gradcam_explanation.png`
- `comprehensive_fl_analysis.png`
- `final_trust_analysis.png`

### Integration with Other Tools

The API can be accessed programmatically:

```python
import requests

# Start training
response = requests.post('http://localhost:5000/api/start', json={
    'num_rounds': 10,
    'use_fedprox': True
})

# Get status
status = requests.get('http://localhost:5000/api/status').json()
print(status)
```

## Performance Tips

1. **Reduce epochs** - Faster training per round
2. **Smaller batch sizes** - Lower memory usage
3. **Fewer rounds** - Quicker experiments
4. **Disable MAML** - Skip personalization for speed

## Screenshots

The dashboard includes:
- 📊 Interactive line charts (Chart.js)
- 🎨 Color-coded client cards
- 🔴 Red highlighting for faulty clients
- 📈 Real-time metric updates
- 🎯 Responsive grid layout

## Next Steps

After running the web UI:

1. **Experiment** with different configurations
2. **Monitor** trust score convergence
3. **Analyze** faulty client detection
4. **Generate** Grad-CAM explanations
5. **Export** results for your report

## Support

For issues or questions:
- Check the activity log for errors
- Review browser console (F12)
- Ensure all dependencies are installed
- Verify datasets are in place

## Credits

Built with:
- Flask (Web framework)
- Socket.IO (Real-time communication)
- Bootstrap 5 (UI components)
- Chart.js (Interactive charts)
- Font Awesome (Icons)

---

**Enjoy your Adaptive FL IoMT Web Dashboard!** 🚀
