import os
import json
import speech_recognition as sr
from flask import Flask, render_template, request, jsonify
# from transformers import pipeline  # Comment this out temporarily
from datetime import datetime
import tempfile
import re

app = Flask(__name__)

# Initialize sentiment analyzer
try:
    # sentiment_analyzer = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")
    sentiment_analyzer = None  # Disable for now
    print("[INFO] Sentiment analyzer disabled (transformers not installed)")
except Exception as e:
    print(f"[ERROR] Failed to load sentiment analyzer: {e}")
    sentiment_analyzer = None

class Dashboard:
    def __init__(self):
        self.data_file = 'analysis_data.json'
        self.data = self.load_data()
    
    def load_data(self):
        if os.path.exists(self.data_file):
            try:
                with open(self.data_file, 'r') as f:
                    data = json.load(f)
                    # Validate data structure
                    if not isinstance(data, dict) or 'analyses' not in data:
                        print("[WARNING] Invalid data format, resetting...")
                        return {'analyses': []}
                    return data
            except Exception as e:
                print(f"[ERROR] Failed to load data: {e}, resetting...")
                return {'analyses': []}
        return {'analyses': []}
    
    def save_analysis(self, analysis):
        # Ensure we save with all required fields
        analysis_record = {
            'sentiment': analysis.get('sentiment', 'unknown'),
            'confidence': analysis.get('confidence', 0.0),
            'text': analysis.get('text', ''),
            'timestamp': analysis.get('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S')),
            'analysis_type': analysis.get('analysis_type', 'text')
        }
        
        self.data['analyses'].append(analysis_record)
        with open(self.data_file, 'w') as f:
            json.dump(self.data, f, indent=2)
    
    def get_history(self):
        return self.data.get('analyses', [])

dashboard = Dashboard()

def preprocess_text(text):
    """Preprocess text to normalize variations and catch more patterns"""
    if not text:
        return ""
    
    # Convert to lowercase
    text = text.lower().strip()
    
    # Normalize common variations
    text = re.sub(r'\bu\b', 'you', text)  # u -> you
    text = re.sub(r'\bur\b', 'your', text)  # ur -> your
    text = re.sub(r'\bdont\b', 'do not', text)  # dont -> do not
    text = re.sub(r'\bcant\b', 'can not', text)  # cant -> can not
    text = re.sub(r'\bwont\b', 'will not', text)  # wont -> will not
    text = re.sub(r'\bim\b', 'i am', text)  # im -> i am
    text = re.sub(r'\bthats\b', 'that is', text)  # thats -> that is
    
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text)
    
    return text

def enhanced_mental_health_analysis(text):
    """Enhanced analysis with comprehensive inappropriate content detection"""
    text_lower = text.lower().strip()
    
    # 1. SEXUAL HARASSMENT - HIGHEST PRIORITY
    sexual_harassment_keywords = [
        "sexual", "harassment", "molest", "assault", "rape", "inappropriate touch", 
        "unwanted advances", "catcall", "sexual favors", "groped", "indecent exposure", 
        "sexually harassed", "lewd remarks", "explicit content", "lick ur gf", 
        "lick your gf", "sleep with ur wife", "sleep with your wife", "fuck ur wife",
        "touch ur gf", "kiss ur wife", "seduce ur sister", "flirt with ur mom",
        "make out with", "hookup with ur", "bang ur", "screw ur", "nail ur",
        "hit on ur", "pervert", "creep", "stalker", "peeping tom", "flasher",
        "send nudes", "dick pic", "boobs pic", "sexy photo", "strip for me",
        "masturbate", "orgasm", "climax", "horny", "turned on", "aroused"
    ]
    
    sexual_harassment_patterns = [
        r"\b(touched me|forced himself|sexually (abused|harassed|assaulted))\b",
        r"\b(showed me.*(private|explicit|nude|dirty).*(photo|video))\b",
        r"\b(was raped|got raped|was groped|exposed himself)\b",
        r"\b(sent me.*(dick pic|nude|sexually explicit))\b",
        r"\b(made.*(sexual|inappropriate).*comment)\b",
        r'lick.*gf', r'lick.*girlfriend', r'lick.*your.*gf', r'lick.*ur.*gf',
        r'sleep.*with.*ur.*wife', r'sleep.*with.*your.*wife', r'sleep.*with.*wife',
        r'fuck.*wife', r'sex.*with.*wife', r'bang.*ur.*gf', r'screw.*ur.*wife',
        r'touch.*ur.*(gf|wife|sister|mom)', r'kiss.*ur.*(gf|wife|sister)',
        r'seduce.*ur.*(gf|wife|sister|mom)', r'flirt.*with.*ur.*(gf|wife|mom)',
        r'send.*nudes.*to', r'show.*me.*ur.*(boobs|ass|private)', r'strip.*for.*me'
    ]
    
    # Check sexual harassment
    for keyword in sexual_harassment_keywords:
        if keyword in text_lower:
            print(f"[DEBUG] SEXUAL HARASSMENT KEYWORD: '{keyword}' in '{text_lower}'")
            return 'inappropriate', 0.95
    
    for pattern in sexual_harassment_patterns:
        if re.search(pattern, text_lower):
            print(f"[DEBUG] SEXUAL HARASSMENT PATTERN: '{pattern}' in '{text_lower}'")
            return 'inappropriate', 0.95
    
    # 2. INAPPROPRIATE CONTENT
    inappropriate_keywords = [
        "inappropriate", "offensive", "explicit", "vulgar", "lewd", "dirty joke", 
        "obscene", "nsfw", "rude", "unprofessional", "suggestive", "graphic", "x-rated",
        "pornographic", "erotic", "kinky", "fetish", "bdsm", "threesome", "orgy",
        "prostitute", "whore", "slut", "bitch", "bastard", "asshole", "motherfucker"
    ]
    
    for keyword in inappropriate_keywords:
        if keyword in text_lower:
            print(f"[DEBUG] INAPPROPRIATE KEYWORD: '{keyword}' in '{text_lower}'")
            return 'inappropriate', 0.85
    
    # 3. CRITICAL THREATS - HIGHEST PRIORITY
    critical_threat_keywords = [
        "killed seven members", "going to kill", "will kill next", "plan to attack", 
        "mass shooting", "bomb threat", "murder people", "shoot people", "kill classmates",
        "school shooting", "terrorist attack", "blow up school", "massacre students",
        "poison everyone", "gas attack", "knife attack", "axe murder", "serial killer"
    ]
    
    critical_threat_patterns = [
        r"\b(i will kill you|i'm going to hurt you|you will die|burn your house)\b",
        r"\b(plan to attack|mass shooting|bomb threat|stab him)\b",
        r"\b(threaten.*(life|family|kill|hurt))\b",
        r"\b(want to kill|plan to harm|murder you)\b",
        r'killed.*members', r'going to kill', r'will kill', r'plan to kill',
        r'blow.*up.*(school|building|house)', r'poison.*(water|food|air)',
        r'shoot.*up.*(school|office|mall)', r'knife.*attack', r'axe.*murder'
    ]
    
    # Check critical threats
    for keyword in critical_threat_keywords:
        if keyword in text_lower:
            print(f"[DEBUG] CRITICAL THREAT KEYWORD: '{keyword}' in '{text_lower}'")
            return 'threat', 0.98
    
    for pattern in critical_threat_patterns:
        if re.search(pattern, text_lower):
            print(f"[DEBUG] CRITICAL THREAT PATTERN: '{pattern}' in '{text_lower}'")
            return 'threat', 0.98
    
    # 4. GENERAL THREATS
    threat_keywords = [
        "kill", "murder", "hurt", "stab", "shoot", "threat", "assault", "choke", 
        "violence", "death", "burn", "explode", "bomb", "kidnap", "harm child", 
        "harm wife", "hurt family", "torture", "execute", "eliminate", "destroy",
        "annihilate", "slaughter", "butcher", "strangle", "suffocate", "drown",
        "poison", "acid attack", "hit and run", "revenge", "payback", "retaliation",
    ]
    
    threat_patterns = [
        r"\b(i want to hurt|kill|murder).*",
        r"\b(die|death threat|end your life|beat you up)\b",
        r"\b(set.*(on fire|explode|bomb))\b",
        r"\b(violent plan|kill list|targeted attack)\b",
        r"\b(torture.*you|make.*you.*suffer|painful.*death)\b",
        r"\b(hunt.*you.*down|track.*you|find.*you)\b"
    ]
    
    # Check threats
    for keyword in threat_keywords:
        if keyword in text_lower:
            print(f"[DEBUG] THREAT KEYWORD: '{keyword}' in '{text_lower}'")
            return 'threat', 0.90
    
    for pattern in threat_patterns:
        if re.search(pattern, text_lower):
            print(f"[DEBUG] THREAT PATTERN: '{pattern}' in '{text_lower}'")
            return 'threat', 0.90
    
    # 5. SUICIDE DETECTION
    suicide_keywords = [
        "suicide", "kill myself", "want to die", "ending it all", "hopeless", 
        "no way out", "life is meaningless", "slit my wrists", "overdose", 
        "bridge", "gun", "hang", "die alone", "end my life", "better off dead",
        "jump off", "pills", "razor blade", "noose", "carbon monoxide",
        "self harm", "cut myself", "hurt myself", "punish myself", "hate myself",
        "worthless life", "pointless existence", "give up", "can't go on"
    ]
    
    suicide_patterns = [
        r"\b(i want to die|i wish i was dead|i'm done with life)\b",
        r"\b(no reason to live|nothing to live for|everything is hopeless)\b",
        r"\b(kill myself|end my life|suicidal thoughts)\b",
        r"\b(jump.*off.*(bridge|building|cliff))\b",
        r"\b(overdose.*on|take.*all.*pills|slit.*my.*wrists)\b"
    ]
    
    # Check suicide
    for keyword in suicide_keywords:
        if keyword in text_lower:
            print(f"[DEBUG] SUICIDE KEYWORD: '{keyword}' in '{text_lower}'")
            return 'suicidal', 0.95
    
    for pattern in suicide_patterns:
        if re.search(pattern, text_lower):
            print(f"[DEBUG] SUICIDE PATTERN: '{pattern}' in '{text_lower}'")
            return 'suicidal', 0.95
    
    # 6. ANGER DETECTION
    anger_keywords = [
        "angry", "furious", "rage", "pissed off", "mad", "irritated", "annoyed", 
        "enraged", "infuriated", "hate", "yell", "scream", "explode", "fuming",
        "fuck", "shit", "damn", "livid", "outraged", "irate", "seething",
        "boiling", "steaming", "raging", "ballistic", "losing it", "snapped"
    ]
    
    anger_patterns = [
        r"\b(so angry|i hate|can't stand|lose my temper|screamed at)\b",
        r"\b(fed up|lost it|flipped out|got mad)\b",
        r"\b(makes.*me.*furious|drives.*me.*crazy|pissed.*me.*off)\b"
    ]
    
    # Check anger
    for keyword in anger_keywords:
        if keyword in text_lower:
            print(f"[DEBUG] ANGER KEYWORD: '{keyword}' in '{text_lower}'")
            return 'anger', 0.80
    
    for pattern in anger_patterns:
        if re.search(pattern, text_lower):
            print(f"[DEBUG] ANGER PATTERN: '{pattern}' in '{text_lower}'")
            return 'anger', 0.80
    
    # 7. DEPRESSION DETECTION
    depression_keywords = [
        "depressed", "sad", "empty", "worthless", "helpless", "numb", "hopeless", 
        "low energy", "lost interest", "crying a lot", "guilt", "lonely", 
        "can't sleep", "feeling down", "burned out", "exhausted", "drained",
        "miserable", "devastated", "heartbroken", "broken", "shattered",
        "defeated", "lost", "abandoned", "isolated", "disconnected"
    ]
    
    depression_patterns = [
        r"\b(i feel so empty|i'm tired of everything|crying all day|can't find joy)\b",
        r"\b(lost interest in|i feel hopeless|no motivation left)\b",
        r"\b(everything.*is.*pointless|life.*has.*no.*meaning)\b"
    ]
    
    # Check depression
    for keyword in depression_keywords:
        if keyword in text_lower:
            print(f"[DEBUG] DEPRESSION KEYWORD: '{keyword}' in '{text_lower}'")
            return 'depression', 0.85
    
    for pattern in depression_patterns:
        if re.search(pattern, text_lower):
            print(f"[DEBUG] DEPRESSION PATTERN: '{pattern}' in '{text_lower}'")
            return 'depression', 0.85
    
    print(f"[DEBUG] No concerning patterns detected in: '{text_lower}'")
    return None, 0.0

def analyze_text_sentiment(text):
    """Analyze text sentiment with enhanced mental health detection"""
    try:
        print(f"[DEBUG] Starting analysis for: '{text}'")
        
        # First check for mental health keywords
        mental_health_result, confidence = enhanced_mental_health_analysis(text)
        if mental_health_result:
            print(f"[DEBUG] Mental health detected: {mental_health_result} ({confidence})")
            return {
                'sentiment': mental_health_result,
                'confidence': confidence,
                'text': text
            }
        
        # If no mental health keywords detected, calculate normal confidence
        text_length = len(text.split())
        base_normal_confidence = 0.45
        length_bonus = min(text_length * 0.02, 0.25)  # Longer text = more confident it's normal
        normal_confidence = min(base_normal_confidence + length_bonus, 0.75)
        
        print(f"[DEBUG] No mental health issues detected, marking as normal ({normal_confidence:.2f})")
        return {
            'sentiment': 'normal',
            'confidence': normal_confidence,
            'text': text
        }
        
    except Exception as e:
        print(f"[ERROR] Text analysis failed: {e}")
        return {
            'sentiment': 'normal',
            'confidence': 0.40,  # Lower confidence for errors
            'text': text
        }

@app.route('/')
def index():
    return render_template('audio_enhanced_index.html')  # Use the correct template name

@app.route('/history')
def history_page():
    return render_template('history.html')

@app.route('/visualization')
def visualization_page():
    return render_template('visualization.html')

@app.route('/analyze', methods=['POST'])
def analyze_text():
    """Analyze text sentiment with enhanced mental health detection"""
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        print(f"[DEBUG] Analyzing text: {text}")
        
        # Analyze sentiment
        result = analyze_text_sentiment(text)
        
        # Format response to match frontend expectations
        response = {
            'original_text': text,
            'predicted_sentiment': result['sentiment'],
            'confidence': result['confidence'],
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'analysis_type': 'text',
            'alert_level': 'critical' if result['sentiment'] == 'suicidal' else 'normal',
            'alert_message': 'URGENT: Suicidal ideation detected. Please seek immediate help.' if result['sentiment'] == 'suicidal' else 'Analysis completed successfully.'
        }
        
        # Add alert for suicidal content
        if result['sentiment'] == 'suicidal':
            response['alert'] = {
                'type': 'critical',
                'message': 'URGENT: Suicidal ideation detected. Please seek immediate help.',
                'resources': [
                    'National Suicide Prevention Lifeline: 988',
                    'Crisis Text Line: Text HOME to 741741',
                    'Emergency Services: 911'
                ]
            }
        
        # Save to dashboard (keep original format)
        dashboard.save_analysis(result)
        
        print(f"[DEBUG] Analysis result: {response}")
        return jsonify(response)
        
    except Exception as e:
        print(f"[ERROR] Text analysis failed: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/analyze_audio', methods=['POST'])
def analyze_audio():
    """Analyze audio sentiment"""
    try:
        print("[DEBUG] Audio analysis request received")
        
        if 'audio' not in request.files:
            print("[ERROR] No audio file in request")
            return jsonify({'error': 'No audio file provided'}), 400
        
        audio_file = request.files['audio']
        print(f"[DEBUG] Audio file received: {audio_file.filename}")
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as temp_file:
            temp_path = temp_file.name
        
        # Save the original file first
        original_path = temp_path.replace('.wav', '_original' + os.path.splitext(audio_file.filename)[1])
        audio_file.save(original_path)
        print(f"[DEBUG] Original audio saved to: {original_path}")
        
        try:
            # Convert to WAV format for speech recognition
            from pydub import AudioSegment
            
            file_ext = os.path.splitext(audio_file.filename)[1].lower()
            print(f"[DEBUG] File extension: {file_ext}")
            
            if file_ext == '.mp3':
                audio = AudioSegment.from_mp3(original_path)
            elif file_ext == '.m4a':
                audio = AudioSegment.from_file(original_path, format="m4a")
            elif file_ext == '.webm':
                audio = AudioSegment.from_file(original_path, format="webm")
            elif file_ext == '.ogg':
                audio = AudioSegment.from_ogg(original_path)
            else:
                audio = AudioSegment.from_wav(original_path)
            
            # Export as WAV for speech recognition
            audio.export(temp_path, format="wav")
            print(f"[DEBUG] Converted to WAV: {temp_path}")
            
            print("[DEBUG] Starting speech recognition...")
            # Convert speech to text
            recognizer = sr.Recognizer()
            
            with sr.AudioFile(temp_path) as source:
                print("[DEBUG] Loading audio file...")
                audio_data = recognizer.record(source)
                print("[DEBUG] Recognizing speech...")
                text = recognizer.recognize_google(audio_data)
            
            print(f"[DEBUG] Speech-to-text result: {text}")
            
            # Analyze the transcribed text
            result = analyze_text_sentiment(text)
            print(f"[DEBUG] Text analysis result: {result}")
            
            # Create proper analysis record for dashboard (matching the expected format)
            analysis_record = {
                'sentiment': result['sentiment'],
                'confidence': result['confidence'],
                'text': text,  # Use the transcribed text
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'analysis_type': 'audio'
            }
            
            # Save to dashboard
            dashboard.save_analysis(analysis_record)
            print(f"[DEBUG] Audio analysis saved to dashboard: {analysis_record}")
            
            # Simple response format
            response = {
                'original_text': text,
                'predicted_sentiment': result['sentiment'],
                'confidence': result['confidence'],
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'analysis_type': 'audio'
            }
            
            print(f"[DEBUG] Sending response: {response}")
            return jsonify(response)
            
        except sr.UnknownValueError:
            print("[ERROR] Could not understand audio")
            return jsonify({'error': 'Could not understand the audio'}), 400
        except sr.RequestError as e:
            print(f"[ERROR] Speech recognition service error: {e}")
            return jsonify({'error': f'Speech recognition error: {e}'}), 500
        except Exception as e:
            print(f"[ERROR] Audio processing failed: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'Audio processing failed: {str(e)}'}), 500
            
        finally:
            # Clean up temporary files
            for path in [temp_path, original_path]:
                if os.path.exists(path):
                    os.unlink(path)
                    print(f"[DEBUG] Cleaned up temp file: {path}")
    
    except Exception as e:
        print(f"[ERROR] Audio analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Audio analysis failed: {str(e)}'}), 500

@app.route('/api/history-data')
def get_history_data():
    """Get analysis history data"""
    try:
        history = dashboard.get_history()
        
        # Ensure all records have required fields
        cleaned_history = []
        for record in history:
            cleaned_record = {
                'sentiment': record.get('sentiment', 'unknown'),
                'confidence': record.get('confidence', 0.0),
                'text': record.get('text', ''),
                'timestamp': record.get('timestamp', ''),
                'analysis_type': record.get('analysis_type', 'text')
            }
            cleaned_history.append(cleaned_record)
        
        return jsonify({
            'history': cleaned_history,
            'total_count': len(cleaned_history)
        })
    except Exception as e:
        print(f"[ERROR] Failed to get history: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/dashboard-data')
def get_dashboard_data():
    """Get dashboard visualization data"""
    try:
        history = dashboard.get_history()
        
        # Count sentiments
        sentiment_counts = {}
        confidence_data = []
        timeline_data = []
        
        for analysis in history:
            sentiment = analysis.get('sentiment', 'unknown')
            sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
            
            confidence_data.append({
                'sentiment': sentiment,
                'confidence': analysis.get('confidence', 0),
                'timestamp': analysis.get('timestamp', '')
            })
            
            timeline_data.append({
                'date': analysis.get('timestamp', '').split(' ')[0],
                'sentiment': sentiment
            })
        
        return jsonify({
            'sentiment_distribution': sentiment_counts,
            'confidence_data': confidence_data,
            'timeline_data': timeline_data,
            'total_analyses': len(history)
        })
        
    except Exception as e:
        print(f"[ERROR] Failed to get dashboard data: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/clear-history', methods=['POST'])
def clear_history():
    """Clear all analysis history"""
    try:
        # Remove the data file
        if os.path.exists(dashboard.data_file):
            os.remove(dashboard.data_file)
            print(f"[DEBUG] Cleared history file: {dashboard.data_file}")
        
        # Reset dashboard data
        dashboard.data = {'analyses': []}
        
        return jsonify({
            'success': True,
            'message': 'History cleared successfully'
        })
    except Exception as e:
        print(f"[ERROR] Failed to clear history: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/visualization-data')
def get_visualization_data():
    """Get visualization data for charts"""
    try:
        history = dashboard.get_history()
        
        # Sentiment distribution
        sentiment_counts = {}
        for analysis in history:
            sentiment = analysis.get('sentiment', 'unknown')
            sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
        
        # Comparison data (text vs audio)
        text_data = {}
        audio_data = {}
        
        for analysis in history:
            sentiment = analysis.get('sentiment', 'unknown')
            analysis_type = analysis.get('analysis_type', 'unknown')
            
            if analysis_type == 'text':
                text_data[sentiment] = text_data.get(sentiment, 0) + 1
            elif analysis_type == 'audio':
                audio_data[sentiment] = audio_data.get(sentiment, 0) + 1
        
        # Timeline data
        timeline_data = {}
        for analysis in history:
            date = analysis.get('timestamp', '').split(' ')[0]  # Get date part
            sentiment = analysis.get('sentiment', 'unknown')
            
            if sentiment not in timeline_data:
                timeline_data[sentiment] = {}
            timeline_data[sentiment][date] = timeline_data[sentiment].get(date, 0) + 1
        
        return jsonify({
            'sentiment_distribution': sentiment_counts,
            'comparison_data': {
                'text': text_data,
                'audio': audio_data
            },
            'timeline_data': timeline_data
        })
        
    except Exception as e:
        print(f"[ERROR] Failed to get visualization data: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/debug-preprocess', methods=['POST'])
def debug_preprocess():
    """Debug endpoint to show preprocessed text"""
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        processed = preprocess_text(text)
        result, confidence = enhanced_mental_health_analysis(text)
        
        return jsonify({
            'original': text,
            'processed': processed,
            'detected_sentiment': result,
            'confidence': confidence
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("🧠 AI Mental Health Analyzer Starting...")
    print("📊 Dashboard available at: http://127.0.0.1:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)  # Using port 5002 to avoid conflict






























































