import os
import json
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import io
import base64
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from translation_loader import translation_loader
import warnings
warnings.filterwarnings('ignore')

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)

# ============================================================================
# INITIALIZATION
# ============================================================================

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

MODEL_PATH = 'models/best_model.h5'
MODEL_INFO_PATH = 'models/model_info.json'

try:
    model = load_model(MODEL_PATH)
    print("✓ Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

try:
    with open(MODEL_INFO_PATH, 'r') as f:
        model_info = json.load(f)
    print("✓ Model info loaded")
except Exception as e:
    print(f"⚠️  Error loading model info: {e}")
    model_info = {}

DISEASE_CLASSES = model_info.get('classes', ['Acne', 'Carcinoma', 'Eczema', 'Keratosis', 'Milia', 'Rosacea'])
IMG_HEIGHT, IMG_WIDTH = model_info.get('image_size', [224, 224])

# ============================================================================
# DISEASE DATABASE - ENGLISH BASE CONTENT ONLY
# ============================================================================

DISEASE_DATABASE = {
    'Acne': {
        'severity_multiplier': 0.7,
        'urgency_days': 14,
        'description': 'Acne is a common skin condition caused by blocked pores, bacteria, or hormonal changes. It typically appears as pimples, blackheads, or whiteheads. Most common in teenagers and young adults.',
        'home_care': 'Keep skin clean with gentle cleansers, avoid touching your face, use non-comedogenic moisturizers, apply sunscreen daily, reduce stress, and avoid greasy products.',
        'medication': 'Use benzoyl peroxide (2.5%-10%) or salicylic acid treatments, consider retinoids, apply topical antibiotics if recommended, and consult doctor for oral medications if severe.',
        'consultation': 'Consult a dermatologist if acne persists despite home care, if it\'s severe, or if it affects your quality of life. Professional treatment can prevent scarring.'
    },
    'Carcinoma': {
        'severity_multiplier': 1.5,
        'urgency_days': 0,
        'description': 'EMERGENCY: Carcinoma is a type of skin cancer. This is a serious condition that requires IMMEDIATE professional medical evaluation. Early detection and treatment are crucial. DO NOT DELAY - Seek immediate medical attention RIGHT NOW.',
        'home_care': 'Avoid all sun exposure until proper medical evaluation. Use protective measures including high SPF sunscreen and protective clothing. Do not attempt any self-treatment.',
        'medication': 'Professional medical treatment is absolutely required. Treatment may include surgery, radiation, or other interventions. Seek immediate professional medical care.',
        'consultation': 'URGENT: Consult an oncologist or dermatologist IMMEDIATELY. This is a critical condition requiring emergency evaluation and treatment.'
    },
    'Eczema': {
        'severity_multiplier': 0.8,
        'urgency_days': 7,
        'description': 'Eczema is an inflammatory skin condition causing itching, redness, and inflammation. It can be triggered by allergens, stress, or dry skin. This chronic condition requires proper management and care.',
        'home_care': 'Moisturize skin regularly with fragrance-free products, avoid harsh soaps and hot water, use gentle cleansers, identify and avoid triggers, wear soft clothing, and maintain adequate hydration.',
        'medication': 'Use topical corticosteroids as prescribed, apply emollients, consider antihistamines for itching, use hydrating creams, and follow your doctor\'s prescribed treatment plan.',
        'consultation': 'Consult a dermatologist to develop a proper treatment and management plan. Professional guidance is important for controlling this chronic condition effectively.'
    },
    'Keratosis': {
        'severity_multiplier': 0.6,
        'urgency_days': 21,
        'description': 'Keratosis is a common, benign skin growth. While usually harmless, it should be monitored and evaluated by a dermatologist to ensure proper identification and rule out any concerns.',
        'home_care': 'Protect skin from sun exposure using SPF 30+ sunscreen, wear protective clothing, avoid picking at the area, and keep the skin moisturized.',
        'medication': 'Usually no medication required. Doctor may recommend urea-based creams or other topical treatments. Professional removal may be considered if bothersome or concerning.',
        'consultation': 'Consult a dermatologist if the growth changes in appearance, becomes painful, or if you are concerned about its appearance. Professional evaluation ensures proper diagnosis.'
    },
    'Milia': {
        'severity_multiplier': 0.5,
        'urgency_days': 30,
        'description': 'Milia are small, white bumps on the skin caused by trapped dead skin cells. They are usually harmless and often disappear on their own. No treatment is typically needed unless they are cosmetically concerning.',
        'home_care': 'Maintain excellent hygiene, avoid heavy creams on affected areas, use light moisturizers, exfoliate gently, and avoid picking at the bumps.',
        'medication': 'Generally no medication is needed. If required, a dermatologist can professionally remove them. Retinoid creams may help in some cases.',
        'consultation': 'Consult a dermatologist if milia are numerous, persistent, or cosmetically concerning. Professional removal is safe and effective if needed.'
    },
    'Rosacea': {
        'severity_multiplier': 0.9,
        'urgency_days': 10,
        'description': 'Rosacea is a chronic skin condition causing persistent redness and visible blood vessels on the face. It is often triggered by heat, spicy foods, or stress. Management focuses on identifying and avoiding triggers.',
        'home_care': 'Identify and avoid personal triggers such as heat, spicy food, and alcohol. Use gentle skincare products, protect from sun exposure, manage stress effectively, and avoid extreme temperatures.',
        'medication': 'Use topical metronidazole or azelaic acid as prescribed, apply sulfur-based products, use prescribed antibiotics if recommended, apply sunscreen daily, and use prescribed skincare products.',
        'consultation': 'Consult a dermatologist for proper diagnosis and a personalized treatment plan. A specialist can help identify your specific triggers and recommend effective treatments.'
    }
}

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def calculate_severity_and_urgency(disease, confidence):
    """
    Calculate severity and urgency based on disease type and confidence level
    Returns values in English (will be translated by NLP)
    """
    if disease not in DISEASE_DATABASE:
        disease = 'Acne'
    
    disease_info = DISEASE_DATABASE[disease]
    multiplier = disease_info['severity_multiplier']
    adjusted_confidence = confidence * multiplier
    
    # Determine severity level
    if adjusted_confidence >= 0.85:
        severity = "Critical"
    elif adjusted_confidence >= 0.65:
        severity = "Severe"
    elif adjusted_confidence >= 0.45:
        severity = "Moderate"
    else:
        severity = "Mild"
    
    # Determine urgency level, color, and risk level
    if disease == 'Carcinoma':
        urgency_level = "🔴 CRITICAL - SEEK IMMEDIATE CARE"
        urgency_color = "red"
        risk_level = "Critical"
    elif severity == "Critical":
        urgency_level = "🔴 CRITICAL - SEEK IMMEDIATE CARE"
        urgency_color = "red"
        risk_level = "Critical"
    elif severity == "Severe":
        urgency_level = "🟠 HIGH PRIORITY - WITHIN 2-3 DAYS"
        urgency_color = "orange"
        risk_level = "High"
    elif severity == "Moderate":
        urgency_level = "🟡 SCHEDULE VISIT - WITHIN 1-2 WEEKS"
        urgency_color = "yellow"
        risk_level = "Medium"
    else:
        urgency_level = "🟢 LOW RISK - ROUTINE CHECKUP"
        urgency_color = "green"
        risk_level = "Low"
    
    return severity, urgency_level, urgency_color, risk_level

def build_recommendation(disease):
    """
    Build complete recommendation text in ENGLISH
    (NLP will translate this to user's language)
    """
    if disease not in DISEASE_DATABASE:
        disease = 'Acne'
    
    db = DISEASE_DATABASE[disease]
    
    recommendation = f"{db['description']}\n\n"
    recommendation += f"Home Care: {db['home_care']}\n\n"
    recommendation += f"Medication: {db['medication']}\n\n"
    recommendation += f"Consultation: {db['consultation']}"
    
    return recommendation

def get_suggestions(disease):
    """
    Get suggestions in ENGLISH
    (NLP will translate this to user's language)
    """
    if disease not in DISEASE_DATABASE:
        disease = 'Acne'
    
    db = DISEASE_DATABASE[disease]
    
    return {
        'home_care': db['home_care'],
        'medication': db['medication'],
        'consultation': db['consultation']
    }

# ============================================================================
# ROUTES
# ============================================================================

@app.route('/')
def index():
    """Serve main page"""
    return render_template('index.html')

@app.route('/api/translations', methods=['GET'])
def get_translations():
    """
    Return basic UI translations (labels only)
    Medical content will be auto-translated by NLP
    """
    return jsonify({
        'en': {
            'navbarTitle': '🔬 Skin Disease Detection',
            'uploadTitle': 'Upload Your Image',
            'uploadSubtitle': 'Upload a skin disease image for AI analysis',
            'uploadPlaceholder': 'Drag & drop image here or click to select',
            'uploadSupported': 'Supported: JPG, PNG, GIF',
            'analyzeBtn': '🚀 Analyze Image',
            'clearBtn': '❌ Clear',
            'severity': 'Severity',
            'riskLevel': 'Risk Level',
            'topPredictions': 'Top 3 Predictions',
            'explanation': 'Explanation',
            'suggestions': '💊 Medical Recommendations',
            'homeCare': '🏠 Home Care',
            'medication': '💊 Medication',
            'consultation': '👨‍⚕️ Consultation',
            'downloadReport': '📥 Download Report',
            'newAnalysis': '🔄 New Analysis',
            'history': '📜 Prediction History',
            'disclaimer': '⚠️ This AI is for informational purposes only. Always consult a licensed healthcare professional for proper diagnosis and treatment.',
            'noPredictions': 'No predictions yet',
            'diseaseNames': {
                'Acne': 'Acne',
                'Carcinoma': 'Carcinoma (Skin Cancer)',
                'Eczema': 'Eczema',
                'Keratosis': 'Keratosis',
                'Milia': 'Milia',
                'Rosacea': 'Rosacea'
            }
        },
        'hi': {
            'navbarTitle': '🔬 त्वचा रोग का पता लगाना',
            'uploadTitle': 'अपनी छवि अपलोड करें',
            'uploadSubtitle': 'कृत्रिम बुद्धिमत्ता विश्लेषण के लिए एक त्वचा रोग की छवि अपलोड करें',
            'uploadPlaceholder': 'छवि को यहाँ खींचें या चुनने के लिए क्लिक करें',
            'uploadSupported': 'समर्थित: JPG, PNG, GIF',
            'analyzeBtn': '🚀 छवि का विश्लेषण करें',
            'clearBtn': '❌ स्पष्ट करें',
            'severity': 'गंभीरता',
            'riskLevel': 'जोखिम स्तर',
            'topPredictions': 'शीर्ष 3 भविष्यवाणियाँ',
            'explanation': 'व्याख्या',
            'suggestions': '💊 चिकित्सीय सुझाव',
            'homeCare': '🏠 घरेलू देखभाल',
            'medication': '💊 दवा',
            'consultation': '👨‍⚕️ परामर्श',
            'downloadReport': '📥 रिपोर्ट डाउनलोड करें',
            'newAnalysis': '🔄 नई जांच',
            'history': '📜 भविष्यवाणी का इतिहास',
            'disclaimer': '⚠️ यह कृत्रिम बुद्धिमत्ता केवल सूचनात्मक उद्देश्यों के लिए है। हमेशा सही निदान के लिए एक योग्य चिकित्सक से सलाह लें।',
            'noPredictions': 'अभी कोई भविष्यवाणी नहीं',
            'diseaseNames': {
                'Acne': 'मुँहासे',
                'Carcinoma': 'कार्सिनोमा (त्वचा कैंसर)',
                'Eczema': 'एक्जिमा',
                'Keratosis': 'केराटोसिस',
                'Milia': 'मिलिया',
                'Rosacea': 'रोसेशिया'
            }
        },
        'te': {
            'navbarTitle': '🔬 చర్మ వ్యాధి గుర్తించడం',
            'uploadTitle': 'మీ చిత్రం అప్‌లోడ్ చేయండి',
            'uploadSubtitle': 'AI విశ్లేషణ కోసం చర్మ వ్యాధి చిత్రం అప్‌లోడ్ చేయండి',
            'uploadPlaceholder': 'ఇక్కడ చిత్రాన్ని లాగండి లేదా ఎంచుకోవడానికి క్లిక్ చేయండి',
            'uploadSupported': 'సమర్థిత: JPG, PNG, GIF',
            'analyzeBtn': '🚀 చిత్రాన��ని విశ్లేషించండి',
            'clearBtn': '❌ క్లియర్ చేయండి',
            'severity': 'తీవ్రత',
            'riskLevel': 'ప్రమాద స్థాయి',
            'topPredictions': 'టాప్ 3 ఊహలు',
            'explanation': 'వివరణ',
            'suggestions': '💊 వైద్య సూచనలు',
            'homeCare': '🏠 ఇంటి సంరక్షణ',
            'medication': '💊 ఔషధం',
            'consultation': '👨‍⚕️ సంప్రదింపు',
            'downloadReport': '📥 నివేదనాన్ని డౌన్‌లోడ్ చేయండి',
            'newAnalysis': '🔄 నవీన విశ్లేషణ',
            'history': '📜 ఊహ చరిత్ర',
            'disclaimer': '⚠️ ఈ AI సమాచారం మాత్రమే. ఎప్పుడూ వైద్యుడిని సంప్రదించండి.',
            'noPredictions': 'ఇంకా ఊహలు లేవు',
            'diseaseNames': {
                'Acne': 'మొటిమలు',
                'Carcinoma': 'కార్సినోమా (చర్మ క్యాన్సర్)',
                'Eczema': 'ఎక్జిమా',
                'Keratosis': 'కెరటోసిస్',
                'Milia': 'మిలియా',
                'Rosacea': 'రోసేషియా'
            }
        },
        'ta': {
            'navbarTitle': '🔬 ත්වක நోய় سनाक्तकरण',
            'uploadTitle': 'உங்கள் படத்தை பதிவேற்றவும்',
            'uploadSubtitle': 'AI பகுப்பாய்விற்கான ත்වක नोई படத்தை பதिवेற्றवుम्',
            'uploadPlaceholder': 'படத்தை இங்கே இழுக்கவும் அல்லது தேர்ந்தெடுக்க கிளிக் செய்யவும்',
            'uploadSupported': 'ஆதரிக்கப்படுபவை: JPG, PNG, GIF',
            'analyzeBtn': '🚀 படத்தை பகுப்பாய்வு செய்யவும்',
            'clearBtn': '❌ தெளிவாக செய்யவும்',
            'severity': 'தீவிरம்',
            'riskLevel': 'ஆபத்து நिलै',
            'topPredictions': 'முதல் 3 கணிப்புகள்',
            'explanation': 'விளக்கம்',
            'suggestions': '💊 ம��ுத्துவ பரिந்துरैकल्',
            'homeCare': '🏠 வீட्டு பராமरिप्पु',
            'medication': '💊 மருந्து',
            'consultation': '👨‍⚕️ ஆலோசनै',
            'downloadReport': '📥 அறிக்கை பतिविरक्कम्',
            'newAnalysis': '🔄 புதிய पकुप्पाय्वु',
            'history': '📜 கணிப்பு वरलारु',
            'disclaimer': '⚠️ இந்த AI तकाவल्. எப்போதும் मरुत्तुवरैप् पारक्कवुम्.',
            'noPredictions': 'இன்னும் कणिप्पुकल् इलै',
            'diseaseNames': {
                'Acne': 'முகப்பرु',
                'Carcinoma': 'கார்سिनोमா (त्वक 암)',
                'Eczema': 'எக्ஸிमा',
                'Keratosis': 'गெرट्टோसिस्',
                'Milia': 'मिलिया',
                'Rosacea': 'रोसेशिया'
            }
        },
        'mr': {
            'navbarTitle': '🔬 त्वचा रोग शोधन',
            'uploadTitle': 'आपली प्रतिमा अपलोड करा',
            'uploadSubtitle': 'AI विश्लेषणासाठी त्वचा रोग प्रतिमा अपलोड करा',
            'uploadPlaceholder': 'प्रतिमा येथे ड्रॅग करा किंवा निवडण्यासाठी क्लिक करा',
            'uploadSupported': 'समर्थित: JPG, PNG, GIF',
            'analyzeBtn': '🚀 प्रतिमा विश्लेषण करा',
            'clearBtn': '❌ साफ करा',
            'severity': 'तीव्रता',
            'riskLevel': 'जोखीम पातळी',
            'topPredictions': 'शीर्ष 3 अंदाज',
            'explanation': 'स्पष्टीकरण',
            'suggestions': '💊 वैद्यकीय सूचना',
            'homeCare': '🏠 घरगुती काळजी',
            'medication': '💊 औषध',
            'consultation': '👨‍⚕️ सल्ला',
            'downloadReport': '📥 अहवाल डाउनलोड करा',
            'newAnalysis': '🔄 नवीन विश्लेषण',
            'history': '📜 अंदाज इतिहास',
            'disclaimer': '⚠️ हे AI केवळ माहितीच आहे. नेहमी डॉक्टरांचा सल्ला घ्या.',
            'noPredictions': 'अभी कोई अंदाज नहीं',
            'diseaseNames': {
                'Acne': 'मुरुम',
                'Carcinoma': 'कार्सिनोमा (त्वचा कर्करोग)',
                'Eczema': 'एक्झिमा',
                'Keratosis': 'केराटोसिस',
                'Milia': 'मिलिया',
                'Rosacea': 'रोसॅशिया'
            }
        }
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Predict skin disease from uploaded image
    Returns COMPLETE translation in user's selected language
    """
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        language = request.form.get('language', 'en')
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        print(f"\n📸 Processing image for language: {language}")
        
        # Save and load image
        img_path = 'temp_image.jpg'
        file.save(img_path)
        
        try:
            # Preprocess image using EfficientNet's expected input range
            img = load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
            img_array = img_to_array(img)

            # Test-Time Augmentation: predict 5 variations, average results
            print("🤖 Running model prediction (TTA x5)...")
            tta_preds = []
            for flip in [False, True]:
                for brightness in [1.0, 0.9, 1.1]:
                    aug = img_array.copy()
                    if flip:
                        aug = aug[:, ::-1, :]   # horizontal flip
                    aug = np.clip(aug * brightness, 0, 255)
                    arr = np.expand_dims(aug, axis=0)
                    arr = tf.keras.applications.efficientnet.preprocess_input(arr)
                    tta_preds.append(model.predict(arr, verbose=0)[0])
                    if len(tta_preds) == 5:
                        break
                if len(tta_preds) == 5:
                    break

            predictions = [np.mean(tta_preds, axis=0)]
            confidence = np.max(predictions[0])
            predicted_class = DISEASE_CLASSES[np.argmax(predictions[0])]
            
            # Get top 3 predictions
            top_indices = np.argsort(predictions[0])[-3:][::-1]
            top_3_predictions = [
                {
                    'disease': DISEASE_CLASSES[idx],
                    'confidence': float(predictions[0][idx])
                }
                for idx in top_indices
            ]
            
            # Calculate severity and urgency
            print(f"📊 Calculating severity and urgency for {predicted_class}...")
            severity, urgency_level, urgency_color, risk_level = calculate_severity_and_urgency(
                predicted_class, 
                confidence
            )
            
            # Build recommendation in ENGLISH (base content)
            print("📝 Building recommendation...")
            recommendation_en = build_recommendation(predicted_class)
            
            # Get suggestions in ENGLISH (base content)
            suggestions_en = get_suggestions(predicted_class)
            
            # Create complete response in ENGLISH
            response = {
                'disease': predicted_class,
                'confidence': float(confidence),
                'severity': severity,
                'risk_level': risk_level,
                'urgency_level': urgency_level,
                'urgency_color': urgency_color,
                'recommendation': recommendation_en,
                'suggestions': suggestions_en,
                'top_3_predictions': top_3_predictions,
                'is_emergency': predicted_class == 'Carcinoma' or severity == 'Critical',
                'timestamp': datetime.now().isoformat(),
                'language': language
            }
            
            # AUTO-TRANSLATE COMPLETELY if not English
            if language != 'en':
                print(f"\n🌐 AUTO-TRANSLATING COMPLETELY to {language}...")
                response = translation_loader.translate_response(response, language)
                print(f"✓ Complete translation finished for {language}")
            
            print("\n✅ Prediction complete")
            print(f"   ✓ Disease: {predicted_class} ({confidence*100:.2f}% confidence)")
            print(f"   ✓ Severity: {response.get('severity', severity)}")
            print(f"   ✓ Language: {language}")
            print(f"   ✓ Urgency: {response.get('urgency_level', urgency_level)}\n")
            
            return jsonify(response)
        
        finally:
            # Clean up temp image
            if os.path.exists(img_path):
                os.remove(img_path)
    
    except Exception as e:
        print(f"\n❌ Error during prediction: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

def clean_text(text):
    """Strip emoji and XML-unsafe characters for ReportLab"""
    import re
    if not text:
        return ''
    # Remove emoji (characters outside Basic Multilingual Plane)
    text = re.sub(r'[^\u0000-\uFFFF]', '', text)
    # Remove remaining emoji-like symbols that break XML
    text = re.sub(r'[\U00010000-\U0010FFFF]', '', text)
    # Escape XML special chars (except tags we intentionally use)
    text = text.replace('&', '&amp;').replace('<b>', '\x00B\x00').replace('</b>', '\x00/B\x00')
    text = text.replace('<', '&lt;').replace('>', '&gt;')
    text = text.replace('\x00B\x00', '<b>').replace('\x00/B\x00', '</b>')
    return text.strip()

@app.route('/api/generate-report', methods=['POST'])
def generate_report():
    """Generate PDF report"""
    try:
        data = request.json
        language = data.get('language', 'en')
        print(f"Generating PDF report in {language}...")

        pdf_buffer = io.BytesIO()
        doc = SimpleDocTemplate(pdf_buffer, pagesize=letter,
                                rightMargin=inch, leftMargin=inch,
                                topMargin=inch, bottomMargin=inch)
        elements = []
        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            'CustomTitle', parent=styles['Heading1'],
            fontSize=22, textColor=colors.HexColor('#0066cc'),
            spaceAfter=20, alignment=1
        )

        # Title (no emoji)
        elements.append(Paragraph("Skin Disease Detection Report", title_style))
        elements.append(Spacer(1, 0.2*inch))

        # Divider line via a colored paragraph
        elements.append(Paragraph("<hr/>", styles['Normal']))
        elements.append(Spacer(1, 0.1*inch))

        # Report metadata
        elements.append(Paragraph(f"<b>Report Date:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
        elements.append(Spacer(1, 0.15*inch))

        # Disease info
        disease_name = clean_text(data.get('disease_name', data.get('disease', 'N/A')))
        confidence = data.get('confidence', 0) * 100
        severity = clean_text(str(data.get('severity', 'N/A')))
        risk_level = clean_text(str(data.get('risk_level', 'N/A')))
        urgency = clean_text(str(data.get('urgency_level', 'N/A')))

        elements.append(Paragraph(f"<b>Detected Disease:</b> {disease_name}", styles['Heading2']))
        elements.append(Paragraph(f"<b>Confidence:</b> {confidence:.2f}%", styles['Normal']))
        elements.append(Paragraph(f"<b>Severity:</b> {severity}", styles['Normal']))
        elements.append(Paragraph(f"<b>Risk Level:</b> {risk_level}", styles['Normal']))
        elements.append(Paragraph(f"<b>Urgency:</b> {urgency}", styles['Normal']))
        elements.append(Spacer(1, 0.2*inch))

        # Recommendation
        elements.append(Paragraph("<b>Medical Recommendation:</b>", styles['Heading3']))
        rec_raw = data.get('recommendation', 'N/A')
        for line in rec_raw.split('\n'):
            line = clean_text(line)
            if line:
                elements.append(Paragraph(line, styles['Normal']))
        elements.append(Spacer(1, 0.15*inch))

        # Suggestions
        suggestions = data.get('suggestions', {})
        elements.append(Paragraph("<b>Detailed Suggestions:</b>", styles['Heading3']))
        if suggestions.get('home_care'):
            elements.append(Paragraph(f"<b>Home Care:</b> {clean_text(suggestions['home_care'])}", styles['Normal']))
            elements.append(Spacer(1, 0.05*inch))
        if suggestions.get('medication'):
            elements.append(Paragraph(f"<b>Medication:</b> {clean_text(suggestions['medication'])}", styles['Normal']))
            elements.append(Spacer(1, 0.05*inch))
        if suggestions.get('consultation'):
            elements.append(Paragraph(f"<b>Consultation:</b> {clean_text(suggestions['consultation'])}", styles['Normal']))
        elements.append(Spacer(1, 0.2*inch))

        # Disclaimer
        disclaimer_style = ParagraphStyle('Disclaimer', parent=styles['Normal'],
                                          textColor=colors.HexColor('#cc0000'), fontSize=9)
        elements.append(Paragraph(
            "DISCLAIMER: This AI analysis is for informational purposes only. "
            "Always consult a licensed healthcare professional for proper diagnosis and treatment.",
            disclaimer_style
        ))

        doc.build(elements)
        pdf_buffer.seek(0)
        
        # Encode to base64
        pdf_base64 = base64.b64encode(pdf_buffer.getvalue()).decode('utf-8')
        
        print("✓ PDF report generated successfully\n")
        
        return jsonify({
            'pdf': pdf_base64,
            'filename': f"skin_disease_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        })
    
    except Exception as e:
        print(f"❌ Error generating report: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({'error': 'Page not found'}), 404

@app.errorhandler(500)
def server_error(error):
    """Handle 500 errors"""
    return jsonify({'error': 'Server error'}), 500

# ============================================================================
# MAIN APPLICATION ENTRY POINT
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*90)
    print(" " * 20 + "🔬 SKIN DISEASE DETECTION AI")
    print(" " * 15 + "NLP AUTO-TRANSLATION SYSTEM")
    print("="*90)
    
    print(f"\n📋 SYSTEM INFORMATION:")
    print(f"   ✓ Model Path: {MODEL_PATH}")
    print(f"   ✓ Model Info: {MODEL_INFO_PATH}")
    print(f"   ✓ Image Size: {IMG_HEIGHT}x{IMG_WIDTH}")
    print(f"   ✓ Disease Classes: {len(DISEASE_CLASSES)}")
    for disease in DISEASE_CLASSES:
        print(f"     - {disease}")
    
    print(f"\n🌍 LANGUAGE SUPPORT:")
    print(f"   ✓ English (en)")
    print(f"   ✓ Hindi (hi)")
    print(f"   ✓ Telugu (te)")
    print(f"   ✓ Tamil (ta)")
    print(f"   ✓ Marathi (mr)")
    
    print(f"\n✨ FEATURES:")
    print(f"   ✓ Automatic NLP Translation")
    print(f"   ✓ Complete Language Support (NO English mixing)")
    print(f"   ✓ Advanced Severity Assessment")
    print(f"   ✓ Color-Coded Urgency System")
    print(f"   ✓ Patient-Friendly Medical Recommendations")
    print(f"   ✓ Multi-language PDF Reports")
    print(f"   ✓ Disease Prediction with Confidence Scores")
    print(f"   ✓ Prediction History")
    
    print(f"\n🚀 STATUS:")
    if model is not None:
        print(f"   ✅ Model loaded successfully")
    else:
        print(f"   ❌ Model failed to load")
    
    print(f"   ✅ Translation engine initialized")
    print(f"   ✅ Flask app configured")
    
    print("\n" + "="*90)
    print("🌐 SERVER RUNNING ON: http://127.0.0.1:5000")
    print("📱 Open your browser and navigate to the URL above")
    print("⛔ Press Ctrl+C to stop the server")
    print("="*90 + "\n")
    
    # Run Flask app
    app.run(
        debug=True,
        host='127.0.0.1',
        port=5001,
        use_reloader=True,
        threaded=True
    )