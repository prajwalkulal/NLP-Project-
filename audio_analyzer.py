import speech_recognition as sr
import whisper
import librosa
import numpy as np
import io
import tempfile
import os
from pydub import AudioSegment
from pydub.utils import which
import warnings
import wave
import struct
warnings.filterwarnings("ignore")

# Try to configure FFmpeg path for pydub
try:
    # Common FFmpeg installation paths on Windows
    ffmpeg_paths = [
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        r"C:\Users\user\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-7.1.1-full_build\bin\ffmpeg.exe"
    ]

    for path in ffmpeg_paths:
        if os.path.exists(path):
            AudioSegment.converter = path
            AudioSegment.ffmpeg = path
            AudioSegment.ffprobe = path.replace("ffmpeg.exe", "ffprobe.exe")
            print(f"[DEBUG] FFmpeg configured at: {path}")
            break
    else:
        # Try to find ffmpeg in PATH
        ffmpeg_path = which("ffmpeg")
        if ffmpeg_path:
            AudioSegment.converter = ffmpeg_path
            AudioSegment.ffmpeg = ffmpeg_path
            print(f"[DEBUG] FFmpeg found in PATH: {ffmpeg_path}")
        else:
            print("[WARNING] FFmpeg not found - WebM/MP4 conversion may not work")
except Exception as e:
    print(f"[WARNING] FFmpeg configuration failed: {e}")

class AudioSentimentAnalyzer:
    def __init__(self):
        """Initialize the audio sentiment analyzer with speech recognition and audio processing capabilities"""
        self.recognizer = sr.Recognizer()
        
        # Try to initialize microphone, but make it optional
        try:
            self.microphone = sr.Microphone()
            self.microphone_available = True
            print("✅ Microphone initialized successfully!")
            
            # Adjust for ambient noise
            try:
                with self.microphone as source:
                    print("Adjusting for ambient noise... Please wait.")
                    self.recognizer.adjust_for_ambient_noise(source, duration=1)
                    print("Ambient noise adjustment complete.")
            except Exception as e:
                print(f"Ambient noise adjustment failed: {e}")
            
        except Exception as e:
            print(f"⚠️ Microphone initialization failed (PyAudio not available): {e}")
            print("📁 File upload analysis will work fine. Live recording disabled.")
            self.microphone = None
            self.microphone_available = False

        # Load Whisper model (using base model for balance of speed and accuracy)
        try:
            self.whisper_model = whisper.load_model("base")
            self.whisper_available = True
            print("Whisper model loaded successfully!")
        except Exception as e:
            print(f"Whisper model loading failed: {e}")
            self.whisper_available = False

    def validate_wav_file(self, file_path):
        """Validate if the file is a proper WAV file using Python's wave module"""
        try:
            print(f"[DEBUG] Validating WAV file: {file_path}")
            with wave.open(file_path, 'rb') as wav_file:
                frames = wav_file.getnframes()
                sample_rate = wav_file.getframerate()
                channels = wav_file.getnchannels()
                sample_width = wav_file.getsampwidth()

                print(f"[DEBUG] WAV file info - Frames: {frames}, Sample Rate: {sample_rate}, Channels: {channels}, Sample Width: {sample_width}")

                if frames > 0 and sample_rate > 0:
                    return True, {
                        'frames': frames,
                        'sample_rate': sample_rate,
                        'channels': channels,
                        'sample_width': sample_width,
                        'duration': frames / sample_rate
                    }
                else:
                    return False, "Invalid WAV file parameters"

        except Exception as e:
            print(f"[DEBUG] WAV validation failed: {e}")
            return False, str(e)
    
    def speech_to_text_google(self, audio_data):
        """Convert speech to text using Google Speech Recognition API"""
        try:
            # Use Google Speech Recognition (free tier)
            text = self.recognizer.recognize_google(audio_data, language='en-US')
            return {
                'success': True,
                'text': text,
                'method': 'Google Speech API',
                'confidence': 'N/A'  # Google API doesn't provide confidence scores in free tier
            }
        except sr.UnknownValueError:
            return {
                'success': False,
                'error': 'Could not understand audio',
                'method': 'Google Speech API'
            }
        except sr.RequestError as e:
            return {
                'success': False,
                'error': f'Google Speech API error: {e}',
                'method': 'Google Speech API'
            }
    
    def speech_to_text_whisper(self, audio_file_path):
        """Convert speech to text using OpenAI Whisper"""
        if not hasattr(self, 'whisper_available') or not self.whisper_available:
            return {
                'success': False,
                'error': 'Whisper model not available',
                'method': 'Whisper'
            }
        
        try:
            # Use Whisper for transcription
            result = self.whisper_model.transcribe(audio_file_path, language='en')
            
            return {
                'success': True,
                'text': result['text'].strip(),
                'method': 'Whisper',
                'confidence': 'High',  # Whisper generally has high accuracy
                'segments': result.get('segments', [])
            }
        except Exception as e:
            return {
                'success': False,
                'error': f'Whisper transcription error: {e}',
                'method': 'Whisper'
            }
    
    def record_audio(self, duration=5):
        """Record audio from microphone for specified duration"""
        if not self.microphone_available:
            return {
                'success': False,
                'error': 'Microphone not available. PyAudio is required for live recording. Please use file upload instead.'
            }
        
        try:
            with self.microphone as source:
                print(f"Recording for {duration} seconds... Speak now!")
                audio_data = self.recognizer.listen(source, timeout=duration+2, phrase_time_limit=duration)
                print("Recording complete!")
                return {
                    'success': True,
                    'audio_data': audio_data
                }
        except sr.WaitTimeoutError:
            return {
                'success': False,
                'error': 'Recording timeout - no speech detected'
            }
        except Exception as e:
            return {
                'success': False,
                'error': f'Recording error: {e}'
            }
    
    def process_audio_file(self, file_path):
        """Process uploaded audio file and convert to text"""
        try:
            print(f"[DEBUG] Starting audio file processing: {file_path}")
            print(f"[DEBUG] File exists: {os.path.exists(file_path)}")
            
            if not os.path.exists(file_path):
                return {
                    'success': False,
                    'error': 'Audio file not found'
                }

            print(f"[DEBUG] File size: {os.path.getsize(file_path)} bytes")

            # Convert to WAV if needed using pydub
            temp_path = file_path
            try:
                from pydub import AudioSegment
                
                # Load audio file
                if file_path.lower().endswith('.webm'):
                    audio = AudioSegment.from_file(file_path, format="webm")
                elif file_path.lower().endswith('.mp3'):
                    audio = AudioSegment.from_mp3(file_path)
                elif file_path.lower().endswith('.m4a'):
                    audio = AudioSegment.from_file(file_path, format="m4a")
                else:
                    audio = AudioSegment.from_wav(file_path)
                
                # Convert to WAV format for better compatibility
                temp_path = file_path.replace(os.path.splitext(file_path)[1], '_converted.wav')
                audio.export(temp_path, format="wav", parameters=["-ar", "16000", "-ac", "1"])
                print(f"[DEBUG] Converted audio to: {temp_path}")
                
            except Exception as e:
                print(f"[DEBUG] Audio conversion failed, using original: {e}")
                temp_path = file_path

            try:
                print(f"[DEBUG] Starting speech-to-text processing...")

                # Try Whisper first
                print(f"[DEBUG] Trying Whisper...")
                whisper_result = self.speech_to_text_whisper(temp_path)
                if whisper_result['success']:
                    print(f"[DEBUG] Whisper succeeded: {whisper_result['text'][:100]}...")
                    return whisper_result
                else:
                    print(f"[DEBUG] Whisper failed: {whisper_result.get('error', 'Unknown error')}")

                # Fallback to Google Speech API
                print(f"[DEBUG] Trying Google Speech API...")
                try:
                    with sr.AudioFile(temp_path) as source:
                        audio_data = self.recognizer.record(source)
                        google_result = self.speech_to_text_google(audio_data)
                        return google_result
                except Exception as e:
                    print(f"[ERROR] Failed to open audio file: {e}")
                    return {
                        'success': False,
                        'error': f'Failed to process audio file: {e}'
                    }

            finally:
                # Clean up converted file
                if temp_path != file_path and os.path.exists(temp_path):
                    os.remove(temp_path)
                    print(f"[DEBUG] Cleaned up converted file: {temp_path}")

        except Exception as e:
            print(f"[ERROR] Audio processing failed: {e}")
            return {
                'success': False,
                'error': f'Audio processing failed: {str(e)}'
            }
    
    def extract_vocal_features(self, audio_file_path):
        """Extract vocal features that might indicate emotional state"""
        try:
            print(f"[DEBUG] Starting vocal feature extraction: {audio_file_path}")

            # Check if file exists
            if not os.path.exists(audio_file_path):
                print(f"[ERROR] Audio file not found for feature extraction: {audio_file_path}")
                return {
                    'success': False,
                    'error': 'Audio file not found for feature extraction'
                }

            # Check if file needs conversion first
            file_extension = os.path.splitext(audio_file_path)[1].lower()
            temp_path = None

            if file_extension in ['.webm', '.mp4', '.m4a']:
                print(f"[DEBUG] Converting {file_extension} file for librosa...")
                try:
                    # Use direct FFmpeg subprocess call
                    ffmpeg_path = r"C:\Users\user\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-7.1.1-full_build\bin\ffmpeg.exe"

                    if os.path.exists(ffmpeg_path):
                        print(f"[DEBUG] Using FFmpeg at: {ffmpeg_path}")

                        # Create temporary wav file
                        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                            temp_path = temp_file.name

                        # Convert using subprocess
                        import subprocess
                        cmd = [
                            ffmpeg_path,
                            '-i', audio_file_path,
                            '-y',  # Overwrite output file
                            temp_path
                        ]

                        print(f"[DEBUG] Running FFmpeg command: {' '.join(cmd)}")
                        result = subprocess.run(cmd, capture_output=True, text=True)

                        if result.returncode == 0:
                            audio_file_path = temp_path
                            print(f"[DEBUG] Converted to temporary WAV: {temp_path}")
                        else:
                            print(f"[WARNING] FFmpeg conversion failed: {result.stderr}")
                            # Continue with original file
                    else:
                        print(f"[WARNING] FFmpeg not found at: {ffmpeg_path}")
                        # Continue with original file
                except Exception as conv_error:
                    print(f"[WARNING] Conversion failed: {conv_error}")
                    # Continue with original file

            print(f"[DEBUG] Loading audio with librosa...")
            # Load audio file
            y, sr_rate = librosa.load(audio_file_path, sr=None)
            print(f"[DEBUG] Audio loaded. Length: {len(y)}, Sample rate: {sr_rate}")

            # Extract features
            features = {}

            print(f"[DEBUG] Extracting pitch features...")
            # Pitch (fundamental frequency)
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr_rate)
            pitch_values = []
            for t in range(pitches.shape[1]):
                index = magnitudes[:, t].argmax()
                pitch = pitches[index, t]
                if pitch > 0:
                    pitch_values.append(pitch)
            
            if pitch_values:
                features['pitch_mean'] = float(np.mean(pitch_values))
                features['pitch_std'] = float(np.std(pitch_values))
                features['pitch_range'] = float(max(pitch_values) - min(pitch_values))
            else:
                features['pitch_mean'] = 0.0
                features['pitch_std'] = 0.0
                features['pitch_range'] = 0.0

            # Speaking rate (zero crossing rate as proxy)
            zcr = librosa.feature.zero_crossing_rate(y)[0]
            features['speaking_rate'] = float(np.mean(zcr))

            # Energy/Volume
            rms = librosa.feature.rms(y=y)[0]
            features['energy_mean'] = float(np.mean(rms))
            features['energy_std'] = float(np.std(rms))

            # Spectral features
            spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr_rate)[0]
            features['spectral_centroid_mean'] = float(np.mean(spectral_centroids))

            # MFCC features (first 13 coefficients)
            mfccs = librosa.feature.mfcc(y=y, sr=sr_rate, n_mfcc=13)
            for i in range(13):
                features[f'mfcc_{i+1}_mean'] = float(np.mean(mfccs[i]))
            
            # Clean up temporary file
            if temp_path and os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                    print(f"[DEBUG] Cleaned up temporary file: {temp_path}")
                except:
                    pass

            return {
                'success': True,
                'features': features
            }

        except Exception as e:
            print(f"[ERROR] Feature extraction error: {e}")
            import traceback
            traceback.print_exc()

            # Clean up temporary file on error
            if temp_path and os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except:
                    pass

            return {
                'success': False,
                'error': f'Feature extraction error: {e}'
            }
    
    def analyze_vocal_emotion(self, features):
        """Analyze vocal features to detect emotional indicators with more sophisticated analysis"""
        if not features:
            return {
                'vocal_emotion': 'Unknown',
                'confidence': 0.0,
                'indicators': []
            }

        indicators = []
        emotion_scores = {
            'anxiety': 0.0,
            'depression': 0.0,
            'stress': 0.0,
            'calm': 0.0,
            'excited': 0.0,
            'normal': 0.0
        }

        # More sophisticated pitch analysis
        pitch_mean = features.get('pitch_mean', 0)
        pitch_std = features.get('pitch_std', 0)

        print(f"[DEBUG] Analyzing audio features - Pitch: {pitch_mean:.1f} Hz, Variation: {pitch_std:.1f}")

        # Much more realistic pitch analysis - most speech is 100-800 Hz and should be normal
        if pitch_mean > 800:  # Extremely high pitch (very rare)
            emotion_scores['excited'] += 0.3
            emotion_scores['anxiety'] += 0.1
            indicators.append(f"Extremely high pitch detected ({pitch_mean:.1f} Hz - very excited/animated)")
        elif pitch_mean > 600:  # Very high pitch (still normal for many speakers)
            emotion_scores['normal'] += 0.4
            emotion_scores['excited'] += 0.3
            indicators.append(f"High pitch range ({pitch_mean:.1f} Hz - animated/expressive)")
        elif pitch_mean > 400:  # High pitch (completely normal)
            emotion_scores['normal'] += 0.5
            emotion_scores['excited'] += 0.1
            indicators.append(f"Normal-high pitch range ({pitch_mean:.1f} Hz - normal speech)")
        elif pitch_mean > 200:  # Normal range
            emotion_scores['normal'] += 0.5
            emotion_scores['calm'] += 0.1
            indicators.append(f"Normal pitch range ({pitch_mean:.1f} Hz - typical speech)")
        elif pitch_mean > 100:  # Normal-low range
            emotion_scores['normal'] += 0.4
            emotion_scores['calm'] += 0.2
            indicators.append(f"Normal-low pitch range ({pitch_mean:.1f} Hz)")
        elif pitch_mean > 50:  # Low pitch
            emotion_scores['calm'] += 0.3
            emotion_scores['normal'] += 0.2
            indicators.append(f"Low pitch detected ({pitch_mean:.1f} Hz - calm/relaxed)")
        else:  # Very low or no pitch detected
            emotion_scores['calm'] += 0.2
            emotion_scores['depression'] += 0.1
            indicators.append(f"Very low/unclear pitch ({pitch_mean:.1f} Hz - quiet/subdued)")

        # Much more realistic pitch variation analysis - high variation is normal in expressive speech
        if pitch_std > 1000:  # Extremely high variation (very rare)
            emotion_scores['excited'] += 0.4
            emotion_scores['anxiety'] += 0.1
            indicators.append(f"Extremely high pitch variation ({pitch_std:.1f} - very intense expression)")
        elif pitch_std > 500:  # Very high variation (normal for expressive speakers)
            emotion_scores['normal'] += 0.4
            emotion_scores['excited'] += 0.3
            indicators.append(f"High pitch variation ({pitch_std:.1f} - very expressive/animated)")
        elif pitch_std > 200:  # High variation (completely normal)
            emotion_scores['normal'] += 0.5
            emotion_scores['excited'] += 0.1
            indicators.append(f"Normal-high pitch variation ({pitch_std:.1f} - expressive speech)")
        elif pitch_std > 50:  # Moderate variation
            emotion_scores['normal'] += 0.5
            emotion_scores['calm'] += 0.1
            indicators.append(f"Moderate pitch variation ({pitch_std:.1f} - normal expression)")
        elif pitch_std > 10:  # Low variation
            emotion_scores['normal'] += 0.4
            emotion_scores['calm'] += 0.2
            indicators.append(f"Stable pitch pattern ({pitch_std:.1f} - controlled speech)")
        elif pitch_std > 2:  # Very low variation
            emotion_scores['calm'] += 0.3
            emotion_scores['normal'] += 0.1
            indicators.append(f"Very stable pitch ({pitch_std:.1f} - calm/monotone)")
        else:  # Very low variation (monotone)
            emotion_scores['depression'] += 0.4
            indicators.append(f"Monotone speech ({pitch_std:.1f} - possible depression/fatigue)")

        # Energy analysis with more detail
        energy_mean = features.get('energy_mean', 0)
        energy_std = features.get('energy_std', 0)

        print(f"[DEBUG] Energy - Mean: {energy_mean:.4f}, Variation: {energy_std:.4f}")

        # More realistic energy analysis
        if energy_mean > 0.2:  # Very high energy (rare)
            emotion_scores['excited'] += 0.4
            emotion_scores['stress'] += 0.1
            indicators.append(f"Very high vocal energy ({energy_mean:.3f} - high excitement)")
        elif energy_mean > 0.1:  # High energy
            emotion_scores['excited'] += 0.3
            emotion_scores['normal'] += 0.1
            indicators.append(f"High vocal energy ({energy_mean:.3f} - energetic/animated)")
        elif energy_mean > 0.05:  # Moderate energy (normal)
            emotion_scores['normal'] += 0.4
            emotion_scores['excited'] += 0.1
            indicators.append(f"Moderate vocal energy ({energy_mean:.3f} - normal)")
        elif energy_mean > 0.02:  # Low-moderate energy
            emotion_scores['normal'] += 0.3
            emotion_scores['calm'] += 0.2
            indicators.append(f"Calm vocal energy ({energy_mean:.3f} - relaxed)")
        elif energy_mean > 0.005:  # Low energy
            emotion_scores['calm'] += 0.3
            emotion_scores['depression'] += 0.1
            indicators.append(f"Low vocal energy ({energy_mean:.3f} - subdued/quiet)")
        else:  # Very low energy
            emotion_scores['calm'] += 0.2
            emotion_scores['depression'] += 0.2
            indicators.append(f"Very low vocal energy ({energy_mean:.3f} - very quiet/tired)")

        # More realistic energy variation analysis
        if energy_std > 0.15:  # Very high energy variation
            emotion_scores['excited'] += 0.3
            emotion_scores['stress'] += 0.2
            indicators.append(f"Very high energy variation ({energy_std:.3f} - very dynamic/intense)")
        elif energy_std > 0.08:  # High energy variation
            emotion_scores['normal'] += 0.3
            emotion_scores['excited'] += 0.2
            indicators.append(f"High energy variation ({energy_std:.3f} - expressive/dynamic)")
        elif energy_std > 0.03:  # Moderate variation
            emotion_scores['normal'] += 0.4
            indicators.append(f"Moderate energy variation ({energy_std:.3f} - normal expression)")
        else:  # Low variation
            emotion_scores['calm'] += 0.2
            emotion_scores['normal'] += 0.1
            indicators.append(f"Stable energy pattern ({energy_std:.3f} - steady/controlled)")

        # Speaking rate analysis (if available)
        speaking_rate = features.get('speaking_rate', 0)
        if speaking_rate > 0:
            print(f"[DEBUG] Speaking rate: {speaking_rate:.3f}")
            if speaking_rate > 0.15:  # Very fast
                emotion_scores['anxiety'] += 0.3
                emotion_scores['stress'] += 0.4
                indicators.append(f"Very rapid speech ({speaking_rate:.3f} - high anxiety/stress)")
            elif speaking_rate > 0.08:  # Fast
                emotion_scores['excited'] += 0.2
                emotion_scores['anxiety'] += 0.1
                indicators.append(f"Fast speech rate ({speaking_rate:.3f} - excitement/mild anxiety)")
            elif speaking_rate < 0.03:  # Very slow
                emotion_scores['depression'] += 0.3
                indicators.append(f"Very slow speech ({speaking_rate:.3f} - low energy/depression)")
            elif speaking_rate < 0.05:  # Slow
                emotion_scores['calm'] += 0.2
                emotion_scores['depression'] += 0.1
                indicators.append(f"Slow speech rate ({speaking_rate:.3f} - calm/subdued)")

        # Determine dominant emotion
        print(f"[DEBUG] Emotion scores before normalization: {emotion_scores}")

        # If no strong indicators, default to normal with higher baseline
        max_score = max(emotion_scores.values())
        if max_score < 0.6:
            emotion_scores['normal'] = 0.8

        # Give normal emotion a significant boost to avoid false positives
        emotion_scores['normal'] += 0.3

        # Reduce anxiety and stress scores to prevent false positives
        emotion_scores['anxiety'] *= 0.5
        emotion_scores['stress'] *= 0.6

        dominant_emotion = max(emotion_scores, key=emotion_scores.get)
        confidence = emotion_scores[dominant_emotion]

        # Adjust confidence based on number of indicators
        confidence_boost = min(len(indicators) * 0.05, 0.2)
        final_confidence = max(0.3, min(confidence + confidence_boost, 0.95))

        print(f"[DEBUG] Final result - Emotion: {dominant_emotion}, Confidence: {final_confidence:.2f}")

        return {
            'vocal_emotion': dominant_emotion.title(),
            'confidence': float(final_confidence),
            'indicators': indicators,
            'all_scores': {k: float(v) for k, v in emotion_scores.items()}
        }

    def comprehensive_audio_analysis(self, audio_file_path):
        """Perform comprehensive audio analysis including speech-to-text and vocal emotion analysis"""
        results = {
            'speech_to_text': None,
            'text_sentiment': None,
            'vocal_features': None,
            'vocal_emotion': None,
            'combined_analysis': None
        }

        # Step 1: Convert speech to text
        print("Converting speech to text...")
        speech_result = self.process_audio_file(audio_file_path)
        results['speech_to_text'] = speech_result

        # Step 2: Analyze text sentiment if speech-to-text succeeded
        if speech_result['success'] and speech_result.get('text'):
            print("Analyzing text sentiment...")
            try:
                # Import the text analysis function from the main app
                from audio_enhanced_app import analyze_text_sentiment
                text_sentiment = analyze_text_sentiment(speech_result['text'])
                results['text_sentiment'] = text_sentiment
                print(f"[DEBUG] Text sentiment: {text_sentiment.get('predicted_sentiment', 'Unknown')}")
            except Exception as e:
                print(f"[WARNING] Text sentiment analysis failed: {e}")
                results['text_sentiment'] = {
                    'success': False,
                    'error': f'Text sentiment analysis failed: {e}'
                }

        # Step 3: Extract vocal features
        print("Extracting vocal features...")
        features_result = self.extract_vocal_features(audio_file_path)
        results['vocal_features'] = features_result

        # Step 4: Analyze vocal emotion
        if features_result['success']:
            print("Analyzing vocal emotion...")
            vocal_emotion = self.analyze_vocal_emotion(features_result['features'])
            results['vocal_emotion'] = vocal_emotion

        # Step 5: Combine text and vocal analysis
        if speech_result['success'] and results['vocal_emotion']:
            combined_analysis = self.combine_text_and_vocal_analysis(
                speech_result['text'],
                results['vocal_emotion']
            )
            results['combined_analysis'] = combined_analysis

        return results

    def combine_text_and_vocal_analysis(self, text, vocal_emotion):
        """Combine text sentiment and vocal emotion analysis for comprehensive assessment"""

        # This would integrate with your existing text sentiment model
        # For now, we'll create a basic combination logic

        text_indicators = []
        vocal_indicators = vocal_emotion.get('indicators', [])

        # Simple keyword-based text analysis (you would replace this with your trained model)
        anxiety_keywords = ['worried', 'anxious', 'nervous', 'scared', 'panic', 'stress']
        depression_keywords = ['sad', 'depressed', 'hopeless', 'empty', 'worthless', 'tired']
        positive_keywords = ['happy', 'good', 'great', 'excellent', 'wonderful', 'amazing']

        text_lower = text.lower()
        text_sentiment = 'neutral'

        if any(word in text_lower for word in depression_keywords):
            text_sentiment = 'depression'
            text_indicators.append("Depression-related keywords detected in speech")
        elif any(word in text_lower for word in anxiety_keywords):
            text_sentiment = 'anxiety'
            text_indicators.append("Anxiety-related keywords detected in speech")
        elif any(word in text_lower for word in positive_keywords):
            text_sentiment = 'positive'
            text_indicators.append("Positive keywords detected in speech")

        # Combine text and vocal analysis
        vocal_emotion_lower = vocal_emotion['vocal_emotion'].lower()
        vocal_confidence = vocal_emotion['confidence']

        # Determine final assessment
        if text_sentiment == vocal_emotion_lower:
            # Text and vocal analysis agree
            final_sentiment = text_sentiment
            confidence = min(vocal_confidence + 0.2, 1.0)  # Boost confidence when they agree
            agreement = "High"
        elif text_sentiment == 'neutral':
            # Text is neutral, rely more on vocal analysis
            final_sentiment = vocal_emotion_lower
            confidence = vocal_confidence * 0.8
            agreement = "Medium"
        elif vocal_emotion_lower == 'normal':
            # Vocal is normal, rely more on text analysis
            final_sentiment = text_sentiment
            confidence = 0.6
            agreement = "Medium"
        else:
            # Text and vocal analysis disagree
            final_sentiment = f"{text_sentiment}/{vocal_emotion_lower}"
            confidence = max(vocal_confidence * 0.5, 0.3)
            agreement = "Low"

        return {
            'final_sentiment': final_sentiment.title(),
            'confidence': float(confidence),
            'agreement_level': agreement,
            'text_sentiment': text_sentiment.title(),
            'vocal_emotion': vocal_emotion['vocal_emotion'],
            'text_indicators': text_indicators,
            'vocal_indicators': vocal_indicators,
            'recommendation': self.generate_recommendation(final_sentiment, confidence)
        }

    def generate_recommendation(self, sentiment, confidence):
        """Generate mental health recommendations based on analysis"""
        sentiment_lower = sentiment.lower()

        if 'depression' in sentiment_lower and confidence > 0.7:
            return {
                'level': 'high',
                'message': 'Strong indicators of depression detected. Please consider speaking with a mental health professional.',
                'resources': ['National Suicide Prevention Lifeline: 988', 'Crisis Text Line: Text HOME to 741741']
            }
        elif 'anxiety' in sentiment_lower and confidence > 0.7:
            return {
                'level': 'medium',
                'message': 'Signs of anxiety detected. Consider relaxation techniques and speaking with a counselor.',
                'resources': ['Deep breathing exercises', 'Mindfulness meditation', 'Professional counseling']
            }
        elif 'stress' in sentiment_lower:
            return {
                'level': 'medium',
                'message': 'Stress indicators detected. Consider stress management techniques.',
                'resources': ['Regular exercise', 'Adequate sleep', 'Time management techniques']
            }
        elif confidence < 0.4:
            return {
                'level': 'low',
                'message': 'Analysis inconclusive. Consider providing a longer audio sample for better assessment.',
                'resources': ['Try speaking for 30-60 seconds', 'Ensure clear audio quality']
            }
        else:
            return {
                'level': 'normal',
                'message': 'Mental health indicators appear within normal range.',
                'resources': ['Continue healthy habits', 'Regular self-care practices']
            }




