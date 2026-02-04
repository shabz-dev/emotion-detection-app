import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import pandas as pd
from datetime import datetime
import time
from PIL import Image
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Emotion Detection App",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .emotion-card {
        padding: 1rem;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 0.5rem 0;
    }
    .stButton>button {
        width: 100%;
    }
    </style>
""", unsafe_allow_html=True)

# Emotion labels and colors
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
EMOTION_COLORS = {
    'angry': '#ff4444',
    'disgust': '#9c27b0',
    'fear': '#795548',
    'happy': '#4caf50',
    'neutral': '#607d8b',
    'sad': '#2196f3',
    'surprise': '#ff9800'
}
EMOTION_EMOJIS = {
    'angry': '😠',
    'disgust': '🤢',
    'fear': '😨',
    'happy': '😊',
    'neutral': '😐',
    'sad': '😢',
    'surprise': '😲'
}

# Initialize session state
if 'emotion_history' not in st.session_state:
    st.session_state.emotion_history = []
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if 'model' not in st.session_state:
    st.session_state.model = None
if 'face_cascade' not in st.session_state:
    st.session_state.face_cascade = None

@st.cache_resource
def load_emotion_model(model_path):
    """Load the trained emotion detection model"""
    try:
        model = load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_resource
def load_face_detector():
    """Load OpenCV face detector"""
    try:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        return face_cascade
    except Exception as e:
        st.error(f"Error loading face detector: {e}")
        return None

def preprocess_face(face_img):
    """Preprocess face image for model prediction"""
    face_resized = cv2.resize(face_img, (48, 48))
    face_normalized = face_resized / 255.0
    face_reshaped = face_normalized.reshape(1, 48, 48, 1)
    return face_reshaped

def detect_emotion(image, model, face_cascade):
    """Detect emotions in an image"""
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(48, 48)
    )
    
    results = []
    annotated_image = image.copy()
    
    for (x, y, w, h) in faces:
        # Extract and preprocess face
        face_roi = gray[y:y+h, x:x+w]
        preprocessed_face = preprocess_face(face_roi)
        
        # Predict emotion
        predictions = model.predict(preprocessed_face, verbose=0)
        emotion_idx = np.argmax(predictions[0])
        emotion = EMOTION_LABELS[emotion_idx]
        confidence = predictions[0][emotion_idx] * 100
        
        # Store all emotion probabilities
        emotion_probs = {EMOTION_LABELS[i]: float(predictions[0][i] * 100) for i in range(len(EMOTION_LABELS))}
        
        # Draw rectangle and label
        color = tuple(int(EMOTION_COLORS[emotion].lstrip('#')[i:i+2], 16) for i in (0, 2, 4))
        cv2.rectangle(annotated_image, (x, y), (x+w, y+h), color, 3)
        
        # Add emotion text
        text = f"{emotion}: {confidence:.1f}%"
        cv2.putText(annotated_image, text, (x, y-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        
        results.append({
            'emotion': emotion,
            'confidence': confidence,
            'probabilities': emotion_probs,
            'bbox': (x, y, w, h),
            'timestamp': datetime.now()
        })
    
    return annotated_image, results

def create_emotion_bar_chart(probabilities):
    """Create a horizontal bar chart for emotion probabilities"""
    df = pd.DataFrame([
        {'Emotion': emotion, 'Probability': prob}
        for emotion, prob in probabilities.items()
    ])
    df = df.sort_values('Probability', ascending=True)
    
    fig = go.Figure(go.Bar(
        x=df['Probability'],
        y=df['Emotion'],
        orientation='h',
        marker=dict(
            color=[EMOTION_COLORS[emotion] for emotion in df['Emotion']],
        ),
        text=df['Probability'].round(1).astype(str) + '%',
        textposition='auto',
    ))
    
    fig.update_layout(
        title="Emotion Confidence Scores",
        xaxis_title="Confidence (%)",
        yaxis_title="Emotion",
        height=400,
        showlegend=False
    )
    
    return fig

def create_history_chart():
    """Create a timeline chart of emotion history"""
    if not st.session_state.emotion_history:
        return None
    
    df = pd.DataFrame(st.session_state.emotion_history)
    
    fig = px.line(
        df,
        x='timestamp',
        y='confidence',
        color='emotion',
        markers=True,
        title='Emotion Detection History Over Time',
        labels={'confidence': 'Confidence (%)', 'timestamp': 'Time'},
        color_discrete_map=EMOTION_COLORS
    )
    
    fig.update_layout(height=400)
    return fig

def export_history_to_csv():
    """Export emotion history to CSV"""
    if not st.session_state.emotion_history:
        return None
    
    df = pd.DataFrame(st.session_state.emotion_history)
    return df.to_csv(index=False).encode('utf-8')

# Main App
def main():
    # Header
    st.markdown('<h1 class="main-header">🎭 Emotion Detection App</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Model upload
        st.subheader("1. Load Model")
        model_file = st.file_uploader("Upload your trained model (.keras or .h5)", type=['keras', 'h5'])
        
        if model_file is not None and not st.session_state.model_loaded:
            with st.spinner("Loading model..."):
                # Save uploaded file temporarily
                with open("temp_model.keras", "wb") as f:
                    f.write(model_file.read())
                
                st.session_state.model = load_emotion_model("temp_model.keras")
                st.session_state.face_cascade = load_face_detector()
                
                if st.session_state.model is not None and st.session_state.face_cascade is not None:
                    st.session_state.model_loaded = True
                    st.success("✅ Model loaded successfully!")
                else:
                    st.error("❌ Failed to load model")
        
        if st.session_state.model_loaded:
            st.success("✅ Model Ready")
        
        st.markdown("---")
        
        # Mode selection
        st.subheader("2. Detection Mode")
        mode = st.radio(
            "Choose mode:",
            ["📸 Image Upload", "🎥 Webcam (Live)"],
            help="Select how you want to detect emotions"
        )
        
        st.markdown("---")
        
        # History controls
        st.subheader("3. History")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Clear", use_container_width=True):
                st.session_state.emotion_history = []
                st.rerun()
        
        with col2:
            if st.session_state.emotion_history:
                csv = export_history_to_csv()
                st.download_button(
                    label="📥 Export",
                    data=csv,
                    file_name=f"emotion_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        
        st.info(f"📊 Total detections: {len(st.session_state.emotion_history)}")
    
    # Main content area
    if not st.session_state.model_loaded:
        st.info("👈 Please upload your trained emotion detection model from the sidebar to get started!")
        
        with st.expander("ℹ️ How to use this app"):
            st.markdown("""
            **Steps to get started:**
            1. Upload your trained `.keras` or `.h5` model file in the sidebar
            2. Choose detection mode: Image Upload or Live Webcam
            3. Detect emotions and view confidence scores
            4. Track emotion history over time
            5. Export results as CSV
            
            **Features:**
            - 🎯 Accurate emotion detection for 7 emotions
            - 📊 Real-time confidence scores
            - 📈 Emotion history tracking
            - 💾 Export detection results
            - 🎨 Beautiful visualizations
            """)
        return
    
    # Image Upload Mode
    if mode == "📸 Image Upload":
        st.subheader("📸 Image Upload Mode")
        
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=['jpg', 'jpeg', 'png'],
            help="Upload an image containing faces"
        )
        
        if uploaded_file is not None:
            # Read image
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Original Image")
                st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)
            
            # Detect emotions
            with st.spinner("Detecting emotions..."):
                annotated_image, results = detect_emotion(
                    image,
                    st.session_state.model,
                    st.session_state.face_cascade
                )
            
            with col2:
                st.markdown("#### Detected Emotions")
                st.image(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB), use_container_width=True)
            
            # Display results
            if results:
                st.success(f"✅ Detected {len(results)} face(s)")
                
                # Add to history
                for result in results:
                    st.session_state.emotion_history.append({
                        'emotion': result['emotion'],
                        'confidence': result['confidence'],
                        'timestamp': result['timestamp']
                    })
                
                # Show detailed results for each face
                for idx, result in enumerate(results):
                    with st.expander(f"Face {idx + 1}: {EMOTION_EMOJIS[result['emotion']]} {result['emotion'].upper()} ({result['confidence']:.1f}%)", expanded=True):
                        # Emotion probabilities chart
                        fig = create_emotion_bar_chart(result['probabilities'])
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Top 3 emotions
                        sorted_emotions = sorted(
                            result['probabilities'].items(),
                            key=lambda x: x[1],
                            reverse=True
                        )[:3]
                        
                        st.markdown("**Top 3 Emotions:**")
                        cols = st.columns(3)
                        for i, (emotion, prob) in enumerate(sorted_emotions):
                            with cols[i]:
                                st.metric(
                                    label=f"{EMOTION_EMOJIS[emotion]} {emotion.capitalize()}",
                                    value=f"{prob:.1f}%"
                                )
            else:
                st.warning("⚠️ No faces detected in the image. Try uploading a different image with clear faces.")
    
    # Webcam Mode
    else:
        st.subheader("🎥 Live Webcam Mode")
        
        st.info("📷 Click 'Start Webcam' to begin real-time emotion detection")
        
        # Webcam controls
        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            start_button = st.button("▶️ Start Webcam", use_container_width=True)
        with col2:
            stop_button = st.button("⏹️ Stop", use_container_width=True)
        
        # Placeholders for webcam feed
        frame_placeholder = st.empty()
        metrics_placeholder = st.empty()
        chart_placeholder = st.empty()
        
        if start_button:
            cap = cv2.VideoCapture(0)
            
            if not cap.isOpened():
                st.error("❌ Cannot access webcam. Please check your camera permissions.")
            else:
                st.success("✅ Webcam started!")
                
                while cap.isOpened():
                    ret, frame = cap.read()
                    
                    if not ret:
                        st.error("Failed to grab frame")
                        break
                    
                    # Detect emotions
                    annotated_frame, results = detect_emotion(
                        frame,
                        st.session_state.model,
                        st.session_state.face_cascade
                    )
                    
                    # Display frame
                    frame_placeholder.image(
                        cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
                        channels="RGB",
                        use_container_width=True
                    )
                    
                    # Display metrics and charts
                    if results:
                        # Add to history
                        for result in results:
                            st.session_state.emotion_history.append({
                                'emotion': result['emotion'],
                                'confidence': result['confidence'],
                                'timestamp': result['timestamp']
                            })
                        
                        # Show latest detection
                        with metrics_placeholder.container():
                            st.markdown("#### Current Detection")
                            cols = st.columns(len(results))
                            for idx, result in enumerate(results):
                                with cols[idx]:
                                    st.metric(
                                        label=f"Face {idx + 1}",
                                        value=f"{EMOTION_EMOJIS[result['emotion']]} {result['emotion'].capitalize()}",
                                        delta=f"{result['confidence']:.1f}%"
                                    )
                        
                        # Show probabilities for first face
                        with chart_placeholder.container():
                            fig = create_emotion_bar_chart(results[0]['probabilities'])
                            st.plotly_chart(fig, use_container_width=True)
                    
                    # Check for stop
                    if stop_button:
                        break
                    
                    time.sleep(0.1)  # Small delay to reduce CPU usage
                
                cap.release()
                st.info("Webcam stopped")
    
    # Emotion History Section
    if st.session_state.emotion_history:
        st.markdown("---")
        st.subheader("📈 Emotion History")
        
        # History chart
        history_fig = create_history_chart()
        if history_fig:
            st.plotly_chart(history_fig, use_container_width=True)
        
        # Summary statistics
        st.markdown("#### Summary Statistics")
        df_history = pd.DataFrame(st.session_state.emotion_history)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            most_common = df_history['emotion'].mode()[0]
            st.metric(
                "Most Common",
                f"{EMOTION_EMOJIS[most_common]} {most_common.capitalize()}"
            )
        
        with col2:
            avg_confidence = df_history['confidence'].mean()
            st.metric("Avg Confidence", f"{avg_confidence:.1f}%")
        
        with col3:
            total_detections = len(df_history)
            st.metric("Total Detections", total_detections)
        
        with col4:
            if len(df_history) > 0:
                time_span = (df_history['timestamp'].max() - df_history['timestamp'].min()).total_seconds()
                st.metric("Time Span", f"{time_span:.0f}s")
        
        # Emotion distribution
        emotion_counts = df_history['emotion'].value_counts()
        fig_dist = go.Figure(data=[go.Pie(
            labels=emotion_counts.index,
            values=emotion_counts.values,
            marker=dict(colors=[EMOTION_COLORS[e] for e in emotion_counts.index]),
            hovertemplate='%{label}: %{value} detections<br>%{percent}<extra></extra>'
        )])
        fig_dist.update_layout(title="Emotion Distribution", height=400)
        st.plotly_chart(fig_dist, use_container_width=True)

if __name__ == "__main__":
    main()
