import os
import json
import cv2
import numpy as np
import librosa
import mediapipe as mp
import random  # <--- NEW IMPORT
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.security import generate_password_hash, check_password_hash
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.graphics.shapes import Drawing, Rect
from datetime import datetime
import uuid

# --- CONFIGURATION ---
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['SECRET_KEY'] = 'super_secret_key_123'

if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

DB_FILE = 'users.json'
QUESTIONS_FILE = 'questions.json' # <--- NEW FILE CONFIG

# --- DATABASE ---
def load_db(file):
    if not os.path.exists(file): return {}
    with open(file, 'r') as f: return json.load(f)

def save_db(file, data):
    with open(file, 'w') as f: json.dump(data, f, indent=4)

# --- NEW ROUTE: GET RANDOM QUESTIONS ---
@app.route('/api/get_test_data', methods=['GET'])
def get_test_data():
    try:
        with open(QUESTIONS_FILE, 'r') as f:
            data = json.load(f)
        
        # Shuffle and pick 10 random Stroop questions
        # If file has fewer than 10, it takes all of them shuffled
        stroop_count = min(len(data['stroop_bank']), 10)
        selected_stroop = random.sample(data['stroop_bank'], stroop_count)
        
        # Pick 1 random Interview question
        selected_interview = random.choice(data['interview_bank'])
        
        return jsonify({
            "success": True,
            "stroop": selected_stroop,
            "interview": selected_interview
        })
    except Exception as e:
        print(f"Error loading questions: {e}")
        # Fallback data if file missing
        return jsonify({
            "success": False,
            "stroop": [{"text": "BLUE", "color": "red"}, {"text": "RED", "color": "blue"}],
            "interview": "Describe your perfect day."
        })

# --- AI INIT ---
mp_holistic = mp.solutions.holistic
holistic = mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# --- HELPER: SCORE BAR GENERATOR ---
def draw_score_bar(score):
    color = colors.limegreen
    if score > 40: color = colors.orange
    if score > 70: color = colors.red
    d = Drawing(200, 15)
    d.add(Rect(0, 0, 200, 10, fillColor=colors.lightgrey, strokeColor=None))
    bar_width = (score / 100) * 200
    d.add(Rect(0, 0, bar_width, 10, fillColor=color, strokeColor=None))
    return d

# --- CORE ANALYSIS ENGINE ---
def analyze_assessment(video_path, audio_path, game_score, transcript, duration):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps: fps = 30
    frame_interval = int(fps) 
    
    frame_count = 0
    processed = 0
    fidget_count = 0
    gaze_distraction = 0
    prev_nose = None
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        if frame_count > (fps * 60): break 
        
        if frame_count % frame_interval == 0:
            frame = cv2.resize(frame, (320, 240))
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)
            processed += 1
            
            if results.left_hand_landmarks or results.right_hand_landmarks:
                fidget_count += 1
            
            if results.face_landmarks:
                nose = results.face_landmarks.landmark[1]
                if prev_nose:
                    dist = np.linalg.norm(np.array([nose.x, nose.y]) - np.array([prev_nose.x, prev_nose.y]))
                    if dist > 0.05: gaze_distraction += 1
                prev_nose = nose
        frame_count += 1
    cap.release()

    try:
        y, sr = librosa.load(audio_path, sr=None, duration=60)
        zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    except:
        zcr = 0.02 

    if processed == 0: processed = 1
    
    score_fidget = min(100, (fidget_count / processed) * 200)
    score_gaze = min(100, (gaze_distraction / processed) * 300)
    
    safe_game_score = min(100, float(game_score)) 
    risk_game = max(0, 100 - safe_game_score)     
    
    score_audio = min(100, (zcr * 1000)) 
    
    keywords = ["morning", "night", "happy", "work", "relax", "food", "family", "friends", "wake", "sleep", "project", "challenge", "hobby", "goal"]
    found_keywords = [word for word in keywords if word in transcript.lower()]
    keyword_score = len(found_keywords) * 10
    
    final_score = (0.25 * score_fidget) + (0.25 * score_gaze) + (0.2 * risk_game) + (0.15 * score_audio) + (0.15 * (100 - keyword_score))
    final_score = round(final_score, 2)

    tips = []
    
    if score_fidget < 30:
        fidget_txt = "Motor activity levels are normal."
    elif score_fidget < 60:
        fidget_txt = "Moderate restlessness detected (frequent hand movements)."
        tips.append("Regular physical exercise can help burn off excess motor energy.")
    else:
        fidget_txt = "High levels of motor hyperactivity detected."
        tips.append("Consider using a 'fidget spinner' or stress ball.")

    if score_gaze < 30:
        gaze_txt = "Visual attention was steady."
    elif score_gaze < 60:
        gaze_txt = "Intermittent distraction detected (head shifting)."
        tips.append("Practice the 'Pomodoro Technique' to build attention stamina.")
    else:
        gaze_txt = "Significant visual inattention detected."
        tips.append("Minimize environmental distractions during work.")

    if risk_game < 30:
        game_txt = "Excellent cognitive performance and reflex speed."
    elif risk_game < 60:
        game_txt = "Average cognitive processing speed. Some delays in reflexes."
        tips.append("Brain training games (Sudoku/Color Match) can improve processing.")
    else:
        game_txt = "Below average cognitive tracking and impulse control."
        tips.append("Break complex tasks into smaller steps to avoid overload.")

    if score_audio < 40:
        audio_txt = "Speech patterns were calm and coherent."
    else:
        audio_txt = "Rapid or pressured speech patterns detected."
        tips.append("Practice 'mindful speaking': take a deep breath before answering.")

    return {
        "total_score": final_score,
        "scores": {
            "fidget": round(score_fidget),
            "gaze": round(score_gaze),
            "game": round(risk_game),
            "audio": round(score_audio),
            "nlp": len(found_keywords)
        },
        "text": {
            "fidget": fidget_txt,
            "gaze": gaze_txt,
            "game": game_txt,
            "audio": audio_txt,
            "nlp": f"Transcript analysis found {len(found_keywords)} relevant keywords ({', '.join(found_keywords)})."
        },
        "tips": tips,
        "transcript": transcript
    }

# --- PDF GENERATOR ---
def create_pdf(user_id, name, data):
    filename = f"{app.config['UPLOAD_FOLDER']}/{user_id}_report.pdf"
    doc = SimpleDocTemplate(filename, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    style_title = ParagraphStyle('MainTitle', parent=styles['Title'], fontSize=24, textColor=colors.darkblue, spaceAfter=20)
    style_heading = ParagraphStyle('MyHeading', parent=styles['Heading2'], fontSize=14, textColor=colors.teal, spaceAfter=10)
    style_body = ParagraphStyle('MyBody', parent=styles['Normal'], fontSize=11, leading=14, spaceAfter=10)
    style_tip = ParagraphStyle('MyTip', parent=styles['Normal'], fontSize=11, textColor=colors.darkgreen, leftIndent=20)

    story.append(Paragraph("NeuroSense AI - Clinical Assessment", style_title))
    story.append(Paragraph(f"<b>Patient Name:</b> {name}", style_body))
    story.append(Paragraph(f"<b>ID:</b> {user_id}", style_body))
    story.append(Paragraph(f"<b>Date:</b> {datetime.now().strftime('%Y-%m-%d')}", style_body))
    story.append(Spacer(1, 20))

    risk_color = colors.green if data['total_score'] < 40 else colors.orange if data['total_score'] < 70 else colors.red
    risk_text = "LOW RISK" if data['total_score'] < 40 else "MODERATE RISK" if data['total_score'] < 70 else "HIGH RISK"
    
    score_data = [[f"Overall ADHD Probability: {data['total_score']}%"], [f"Seriousness Level: {risk_text}"]]
    t = Table(score_data, colWidths=[400])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.whitesmoke),
        ('TEXTCOLOR', (0,1), (-1,-1), risk_color),
        ('FONTSIZE', (0,0), (-1,0), 18),
        ('FONTSIZE', (0,1), (-1,1), 16),
        ('FONTNAME', (0,0), (-1,-1), 'Helvetica-Bold'),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('BOX', (0,0), (-1,-1), 2, risk_color),
        ('BOTTOMPADDING', (0,0), (-1,-1), 12),
        ('TOPPADDING', (0,0), (-1,-1), 12),
    ]))
    story.append(t)
    story.append(Spacer(1, 25))

    modules = [
        ("Motor Activity (Fidgeting)", data['scores']['fidget'], data['text']['fidget']),
        ("Visual Attention (Gaze)", data['scores']['gaze'], data['text']['gaze']),
        ("Cognitive Tracking (Stroop & Focus)", data['scores']['game'], data['text']['game']), 
        ("Verbal Patterns (Audio)", data['scores']['audio'], data['text']['audio']),
        ("Speech Relevance (NLP)", 100 if data['scores']['nlp'] == 0 else 20, data['text']['nlp'])
    ]

    for title, score, text in modules:
        story.append(Paragraph(f"<b>{title}</b>", style_heading))
        bar = draw_score_bar(score)
        story.append(bar)
        story.append(Spacer(1, 5))
        story.append(Paragraph(f"<i>Risk Score: {score}%</i>", style_body))
        story.append(Paragraph(text, style_body))
        story.append(Spacer(1, 15))

    story.append(Paragraph("<b>Recorded Transcript:</b>", style_heading))
    story.append(Paragraph(f"<i>{data['transcript']}</i>", style_body))
    story.append(Spacer(1, 20))

    if data['tips']:
        story.append(Paragraph("<b>Clinical Recommendations:</b>", style_heading))
        for tip in data['tips']:
            story.append(Paragraph(f"• {tip}", style_tip))

    doc.build(story)
    return filename

# --- ROUTES ---
@app.route('/')
def index(): return render_template('index.html')

@app.route('/api/register', methods=['POST'])
def register():
    data = request.json
    users = load_db(DB_FILE)
    if data['email'] in users: return jsonify({"error": "User exists"}), 400
    uid = str(uuid.uuid4())[:8]
    users[data['email']] = {"name": data['name'], "password": generate_password_hash(data['password']), "id": uid}
    save_db(DB_FILE, users)
    return jsonify({"success": True, "id": uid, "name": data['name']})

@app.route('/api/login', methods=['POST'])
def login():
    data = request.json
    users = load_db(DB_FILE)
    user = users.get(data['email'])
    if user and check_password_hash(user['password'], data['password']):
        return jsonify({"success": True, "id": user['id'], "name": user['name']})
    return jsonify({"error": "Invalid credentials"}), 401

@app.route('/api/upload_assessment', methods=['POST'])
def upload():
    try:
        user_id = request.form['user_id']
        game_score = request.form['game_score']
        transcript = request.form['transcript']
        duration = request.form['duration']
        video = request.files['video']
        path = os.path.join(app.config['UPLOAD_FOLDER'], f"{user_id}_vid.webm")
        video.save(path)
        
        results = analyze_assessment(path, path, game_score, transcript, duration)
        users = load_db(DB_FILE)
        name = next((v['name'] for k,v in users.items() if v['id'] == user_id), "Unknown")
        create_pdf(user_id, name, results)
        
        return jsonify({"success": True, "results": results, "pdf_url": f"/download/{user_id}"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/download/<user_id>')
def download_pdf(user_id):
    path = f"{app.config['UPLOAD_FOLDER']}/{user_id}_report.pdf"
    return send_file(path, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True)