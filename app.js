import * as poseDetection from "https://cdn.jsdelivr.net/npm/@tensorflow-models/pose-detection@2.1.0/dist/pose-detection.min.js";
import * as tf from "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.10.0/dist/tf.min.js";
import "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-webgl@4.10.0/dist/tf-backend-webgl.min.js";

class BodyTracker {
    constructor() {
        this.video = document.getElementById('webcam');
        this.canvas = document.getElementById('overlay');
        this.ctx = this.canvas.getContext('2d');
        this.detector = null;
        this.animationId = null;
        this.isDetecting = false;
        
        this.showLines = true;
        this.showPoints = true;
        
        this.setupUI();
    }
    
    setupUI() {
        const startBtn = document.getElementById('startBtn');
        const toggleLinesBtn = document.getElementById('toggleLines');
        const togglePointsBtn = document.getElementById('togglePoints');
        const loader = document.getElementById('loader');
        
        startBtn.addEventListener('click', () => this.init());
        toggleLinesBtn.addEventListener('click', () => {
            this.showLines = !this.showLines;
            toggleLinesBtn.textContent = this.showLines ? 'Hide Lines' : 'Show Lines';
        });
        togglePointsBtn.addEventListener('click', () => {
            this.showPoints = !this.showPoints;
            togglePointsBtn.textContent = this.showPoints ? 'Hide Points' : 'Show Points';
        });
    }
    
    async init() {
        try {
            document.getElementById('loader').classList.remove('hidden');
            document.getElementById('status').textContent = 'Initializing camera...';
            
            await this.setupCamera();
            await this.loadModel();
            
            document.getElementById('startBtn').style.display = 'none';
            document.getElementById('status').textContent = 'Tracking active';
            document.getElementById('loader').classList.add('hidden');
            
            this.startTracking();
        } catch (error) {
            console.error('Error:', error);
            document.getElementById('status').textContent = 'Error: ' + error.message;
            document.getElementById('loader').classList.add('hidden');
        }
    }
    
    async setupCamera() {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 1920 },
                height: { ideal: 1080 },
                facingMode: 'user'
            }
        });
        
        this.video.srcObject = stream;
        
        return new Promise((resolve) => {
            this.video.onloadedmetadata = () => {
                this.canvas.width = this.video.videoWidth;
                this.canvas.height = this.video.videoHeight;
                resolve();
            };
        });
    }
    
    async loadModel() {
        await tf.ready();
        await tf.setBackend('webgl');
        
        const model = poseDetection.SupportedModels.MoveNet;
        const detectorConfig = {
            modelType: poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING,
            enableTracking: true,
            trackerType: poseDetection.TrackerType.BoundingBox
        };
        
        this.detector = await poseDetection.createDetector(model, detectorConfig);
    }
    
    startTracking() {
        this.isDetecting = true;
        this.detectPose();
    }
    
    async detectPose() {
        if (!this.isDetecting) return;
        
        try {
            const poses = await this.detector.estimatePoses(this.video, {
                maxPoses: 1,
                flipHorizontal: false
            });
            
            this.draw(poses);
        } catch (error) {
            console.error('Detection error:', error);
        }
        
        this.animationId = requestAnimationFrame(() => this.detectPose());
    }
    
    draw(poses) {
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        
        if (poses.length > 0) {
            const pose = poses[0];
            this.drawPose(pose);
        }
    }
    
    drawPose(pose) {
        const keypoints = pose.keypoints;
        const skeleton = [
            [5, 7], [7, 9], [6, 8], [8, 10],
            [5, 6], [5, 11], [6, 12], [11, 12],
            [11, 13], [13, 15], [12, 14], [14, 16]
        ];
        
        // Draw lines
        if (this.showLines) {
            this.ctx.strokeStyle = 'rgba(0, 255, 255, 0.8)';
            this.ctx.lineWidth = 3;
            this.ctx.lineCap = 'round';
            
            skeleton.forEach(([startIdx, endIdx]) => {
                const start = keypoints[startIdx];
                const end = keypoints[endIdx];
                
                if (start.score > 0.3 && end.score > 0.3) {
                    this.ctx.beginPath();
                    this.ctx.moveTo(start.x, start.y);
                    this.ctx.lineTo(end.x, end.y);
                    this.ctx.stroke();
                }
            });
        }
        
        // Draw keypoints
        if (this.showPoints) {
            keypoints.forEach((point, index) => {
                if (point.score > 0.3) {
                    const size = index < 5 ? 8 : 5;
                    const alpha = Math.min(point.score * 1.5, 1);
                    
                    // Glow effect
                    this.ctx.shadowBlur = 15;
                    this.ctx.shadowColor = 'rgba(0, 255, 255, 0.8)';
                    
                    this.ctx.fillStyle = `rgba(0, 255, 255, ${alpha})`;
                    this.ctx.beginPath();
                    this.ctx.arc(point.x, point.y, size, 0, 2 * Math.PI);
                    this.ctx.fill();
                    
                    this.ctx.shadowBlur = 0;
                }
            });
        }
    }
    
    stop() {
        this.isDetecting = false;
        if (this.animationId) {
            cancelAnimationFrame(this.animationId);
        }
    }
}

// Initialize the application
new BodyTracker();