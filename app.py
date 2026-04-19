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
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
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
# MULTILINGUAL TRANSLATIONS (Hindi & Telugu) - Accurate medical content
# ============================================================================

MEDICAL_TRANSLATIONS = {
    'hi': {
        'Acne': {
            'disease_name': 'मुँहासे',
            'description': 'मुँहासे एक सामान्य त्वचा रोग है जो बंद रोमछिद्रों, बैक्टीरिया या हार्मोनल परिवर्तनों के कारण होता है। यह आमतौर पर फुंसियों, ब्लैकहेड्स या व्हाइटहेड्स के रूप में प्रकट होता है। यह किशोरों और युवा वयस्कों में सबसे अधिक पाया जाता है।',
            'home_care': 'त्वचा को हल्के क्लींजर से साफ रखें, चेहरे को छूने से बचें, नॉन-कॉमेडोजेनिक मॉइश्चराइजर का उपयोग करें, दैनिक सनस्क्रीन लगाएं, तनाव कम करें और तैलीय उत्पादों से बचें।',
            'medication': 'बेंजोयल पेरोक्साइड (2.5%-10%) या सैलिसिलिक एसिड उपचार का उपयोग करें, रेटिनोइड्स पर विचार करें, अनुशंसित होने पर सामयिक एंटीबायोटिक्स लगाएं, और गंभीर होने पर मौखिक दवाओं के लिए डॉक्टर से परामर्श करें।',
            'consultation': 'यदि घरेलू उपचार के बावजूद मुँहासे बने रहते हैं, गंभीर हैं, या जीवन की गुणवत्ता को प्रभावित करते हैं, तो त्वचा विशेषज्ञ से परामर्श करें। व्यावसायिक उपचार निशान को रोक सकता है।',
        },
        'Carcinoma': {
            'disease_name': 'कार्सिनोमा (त्वचा कैंसर)',
            'description': 'आपातकालीन स्थिति: कार्सिनोमा एक प्रकार का त्वचा कैंसर है। यह एक गंभीर स्थिति है जिसके लिए तुरंत पेशेवर चिकित्सा मूल्यांकन की आवश्यकता है। शीघ्र पहचान और उपचार अत्यंत महत्वपूर्ण है। देरी न करें - अभी तुरंत चिकित्सा सहायता लें।',
            'home_care': 'उचित चिकित्सा मूल्यांकन तक सभी सूर्य के प्रकाश के संपर्क से बचें। उच्च एसपीएफ सनस्क्रीन और सुरक्षात्मक कपड़ों सहित सुरक्षात्मक उपाय करें। कोई भी स्व-उपचार न करें।',
            'medication': 'पेशेवर चिकित्सा उपचार अनिवार्य है। उपचार में सर्जरी, विकिरण या अन्य हस्तक्षेप शामिल हो सकते हैं। तुरंत पेशेवर चिकित्सा देखभाल लें।',
            'consultation': 'अत्यावश्यक: तुरंत एक ऑन्कोलॉजिस्ट या त्वचा विशेषज्ञ से परामर्श करें। यह एक गंभीर स्थिति है जिसके लिए आपातकालीन मूल्यांकन और उपचार की आवश्यकता है।',
        },
        'Eczema': {
            'disease_name': 'एक्जिमा',
            'description': 'एक्जिमा एक सूजन संबंधी त्वचा रोग है जिससे खुजली, लालिमा और सूजन होती है। यह एलर्जेन, तनाव या शुष्क त्वचा से उत्पन्न हो सकता है। इस पुरानी स्थिति के लिए उचित प्रबंधन और देखभाल की आवश्यकता है।',
            'home_care': 'नियमित रूप से सुगंध-मुक्त उत्पादों से त्वचा को नम रखें, कठोर साबुन और गर्म पानी से बचें, हल्के क्लींजर का उपयोग करें, ट्रिगर्स को पहचानें और उनसे बचें, मुलायम कपड़े पहनें और पर्याप्त जलयोजन बनाए रखें।',
            'medication': 'निर्धारित अनुसार सामयिक कॉर्टिकोस्टेरॉइड का उपयोग करें, इमोलिएंट लगाएं, खुजली के लिए एंटीहिस्टामाइन पर विचार करें, हाइड्रेटिंग क्रीम का उपयोग करें और डॉक्टर के निर्धारित उपचार योजना का पालन करें।',
            'consultation': 'उचित उपचार और प्रबंधन योजना विकसित करने के लिए त्वचा विशेषज्ञ से परामर्श करें। इस पुरानी स्थिति को प्रभावी ढंग से नियंत्रित करने के लिए पेशेवर मार्गदर्शन महत्वपूर्ण है।',
        },
        'Keratosis': {
            'disease_name': 'केराटोसिस',
            'description': 'केराटोसिस एक सामान्य, सौम्य त्वचा वृद्धि है। हालांकि यह आमतौर पर हानिरहित है, उचित पहचान के लिए और किसी भी चिंता को दूर करने के लिए त्वचा विशेषज्ञ द्वारा इसकी निगरानी और मूल्यांकन किया जाना चाहिए।',
            'home_care': 'SPF 30+ सनस्क्रीन का उपयोग करके त्वचा को सूर्य के प्रकाश से बचाएं, सुरक्षात्मक कपड़े पहनें, क्षेत्र को न खुजाएं और त्वचा को नमीयुक्त रखें।',
            'medication': 'आमतौर पर कोई दवा नहीं चाहिए। डॉक्टर यूरिया-आधारित क्रीम या अन्य सामयिक उपचार की सिफारिश कर सकते हैं। परेशान करने वाली या चिंताजनक होने पर पेशेवर हटाने पर विचार किया जा सकता है।',
            'consultation': 'यदि वृद्धि की उपस्थिति बदलती है, दर्दनाक हो जाती है, या यदि आप इसकी उपस्थिति के बारे में चिंतित हैं तो त्वचा विशेषज्ञ से परामर्श करें। पेशेवर मूल्यांकन उचित निदान सुनिश्चित करता है।',
        },
        'Milia': {
            'disease_name': 'मिलिया',
            'description': 'मिलिया फंसी हुई मृत त्वचा कोशिकाओं के कारण त्वचा पर छोटे, सफेद उभार होते हैं। ये आमतौर पर हानिरहित होते हैं और अक्सर अपने आप ही गायब हो जाते हैं। जब तक वे सौंदर्य की दृष्टि से चिंताजनक न हों, आमतौर पर कोई उपचार आवश्यक नहीं होता।',
            'home_care': 'उत्कृष्ट स्वच्छता बनाए रखें, प्रभावित क्षेत्रों पर भारी क्रीम से बचें, हल्के मॉइश्चराइजर का उपयोग करें, धीरे से एक्सफोलिएट करें और उभारों को न छूएं।',
            'medication': 'आमतौर पर कोई दवा नहीं चाहिए। यदि आवश्यक हो, तो एक त्वचा विशेषज्ञ उन्हें पेशेवर रूप से हटा सकते हैं। कुछ मामलों में रेटिनोइड क्रीम मदद कर सकती है।',
            'consultation': 'यदि मिलिया अधिक, लगातार या सौंदर्य की दृष्टि से चिंताजनक हों, तो त्वचा विशेषज्ञ से परामर्श करें। यदि आवश्यक हो तो पेशेवर हटाना सुरक्षित और प्रभावी है।',
        },
        'Rosacea': {
            'disease_name': 'रोसेशिया',
            'description': 'रोसेशिया एक पुरानी त्वचा स्थिति है जो चेहरे पर लगातार लालिमा और दृश्यमान रक्त वाहिकाओं का कारण बनती है। यह अक्सर गर्मी, मसालेदार भोजन या तनाव से शुरू होती है। प्रबंधन ट्रिगर्स को पहचानने और उनसे बचने पर केंद्रित है।',
            'home_care': 'गर्मी, मसालेदार भोजन और शराब जैसे व्यक्तिगत ट्रिगर्स को पहचानें और उनसे बचें। हल्के त्वचा देखभाल उत्पादों का उपयोग करें, सूर्य के प्रकाश से सुरक्षा करें, प्रभावी ढंग से तनाव को प्रबंधित करें और अत्यधिक तापमान से बचें।',
            'medication': 'निर्धारित अनुसार सामयिक मेट्रोनिडाजोल या एजेलेइक एसिड का उपयोग करें, सल्फर-आधारित उत्पाद लगाएं, अनुशंसित होने पर निर्धारित एंटीबायोटिक्स का उपयोग करें, दैनिक सनस्क्रीन लगाएं।',
            'consultation': 'उचित निदान और व्यक्तिगत उपचार योजना के लिए त्वचा विशेषज्ञ से परामर्श करें। एक विशेषज्ञ आपके विशिष्ट ट्रिगर्स को पहचानने और प्रभावी उपचार की सिफारिश करने में मदद कर सकता है।',
        },
    },
    'te': {
        'Acne': {
            'disease_name': 'మొటిమలు',
            'description': 'మొటిమలు అడ్డుపడిన రంధ్రాలు, బాక్టీరియా లేదా హార్మోన్ మార్పుల వల్ల కలిగే సాధారణ చర్మ సమస్య. ఇవి సాధారణంగా మొటిమలు, బ్లాక్‌హెడ్స్ లేదా వైట్‌హెడ్స్ రూపంలో కనిపిస్తాయి. యుక్తవయసు మరియు యువ వయోజనులలో అత్యంత సాధారణం.',
            'home_care': 'సున్నితమైన క్లెన్జర్‌తో చర్మాన్ని శుభ్రంగా ఉంచండి, మీ ముఖాన్ని తాకడం మానుకోండి, నాన్-కోమెడోజెనిక్ మాయిశ్చరైజర్ ఉపయోగించండి, రోజూ సన్‌స్క్రీన్ వేసుకోండి, ఒత్తిడి తగ్గించుకోండి మరియు నూనె ఉత్పత్తులు మానుకోండి.',
            'medication': 'బెంజోయల్ పెరాక్సైడ్ (2.5%-10%) లేదా సాలిసిలిక్ యాసిడ్ చికిత్స ఉపయోగించండి, రెటినాయిడ్‌లు పరిశీలించండి, సిఫార్సు చేయబడినప్పుడు టాపికల్ యాంటీబయోటిక్‌లు వేసుకోండి, తీవ్రంగా ఉంటే నోటి మందులకు డాక్టర్‌ను సంప్రదించండి.',
            'consultation': 'ఇంటి చికిత్స తర్వాత కూడా మొటిమలు కొనసాగితే, తీవ్రంగా ఉంటే లేదా జీవన నాణ్యతను ప్రభావితం చేస్తే చర్మ వైద్యుని సంప్రదించండి. వృత్తిపర చికిత్స మచ్చలను నివారించగలదు.',
        },
        'Carcinoma': {
            'disease_name': 'కార్సినోమా (చర్మ క్యాన్సర్)',
            'description': 'అత్యవసర స్థితి: కార్సినోమా ఒక రకమైన చర్మ క్యాన్సర్. ఇది వెంటనే వృత్తిపర వైద్య అంచనా అవసరమయ్యే తీవ్రమైన స్థితి. ముందస్తు గుర్తింపు మరియు చికిత్స చాలా ముఖ్యమైనవి. ఆలస్యం చేయకండి - ఇప్పుడే వైద్య సహాయం తీసుకోండి.',
            'home_care': 'సరైన వైద్య అంచనా వరకు అన్ని సూర్యరశ్మి బహిర్గతాన్ని నివారించండి. అధిక SPF సన్‌స్క్రీన్ మరియు రక్షిత దుస్తులతో రక్షణ చర్యలు తీసుకోండి. స్వయం చికిత్స చేసుకోవడం మానుకోండి.',
            'medication': 'వృత్తిపర వైద్య చికిత్స తప్పనిసరిగా అవసరం. చికిత్సలో శస్త్రచికిత్స, రేడియేషన్ లేదా ఇతర జోక్యాలు ఉండవచ్చు. వెంటనే వృత్తిపర వైద్య సంరక్షణ పొందండి.',
            'consultation': 'అత్యవసరం: వెంటనే ఒంకాలజిస్ట్ లేదా చర్మ వైద్యుని సంప్రదించండి. ఇది అత్యవసర అంచనా మరియు చికిత్స అవసరమయ్యే తీవ్రమైన స్థితి.',
        },
        'Eczema': {
            'disease_name': 'ఎక్జిమా',
            'description': 'ఎక్జిమా దురద, ఎరుపు మరియు వాపు కలిగించే వాపు చర్మ వ్యాధి. ఇది అలెర్జెన్లు, ఒత్తిడి లేదా పొడి చర్మం వల్ల ప్రేరేపించబడవచ్చు. ఈ దీర్ఘకాలిక వ్యాధికి సరైన నిర్వహణ మరియు సంరక్షణ అవసరం.',
            'home_care': 'సుగంధం లేని ఉత్పత్తులతో చర్మాన్ని క్రమం తప్పకుండా తేమగా ఉంచండి, కఠినమైన సోపు మరియు వేడి నీటిని మానుకోండి, సున్నితమైన క్లెన్జర్లు ఉపయోగించండి, ట్రిగ్గర్లను గుర్తించి నివారించండి, మృదువైన దుస్తులు ధరించండి.',
            'medication': 'నిర్దేశించిన విధంగా టాపికల్ కార్టికోస్టెరాయిడ్‌లు ఉపయోగించండి, ఎమోలియెంట్లు వేసుకోండి, దురదకు యాంటీహిస్టమైన్‌లు పరిశీలించండి, హైడ్రేటింగ్ క్రీమ్‌లు ఉపయోగించండి మరియు డాక్టర్ నిర్దేశించిన చికిత్స పద్ధతిని పాటించండి.',
            'consultation': 'సరైన చికిత్స మరియు నిర్వహణ ప్రణాళికను రూపొందించడానికి చర్మ వైద్యుని సంప్రదించండి. ఈ దీర్ఘకాలిక వ్యాధిని సమర్థవంతంగా నియంత్రించడానికి వృత్తిపర మార్గదర్శకత్వం ముఖ్యమైనది.',
        },
        'Keratosis': {
            'disease_name': 'కెరటోసిస్',
            'description': 'కెరటోసిస్ ఒక సాధారణ, నిరపాయమైన చర్మ పెరుగుదల. సాధారణంగా హాని చేయదు, అయితే సరైన గుర్తింపు మరియు ఏదైనా సమస్యలను తోసిపుచ్చడానికి చర్మ వైద్యుడు పర్యవేక్షించాలి మరియు అంచనా వేయాలి.',
            'home_care': 'SPF 30+ సన్‌స్క్రీన్ ఉపయోగించి చర్మాన్ని సూర్యరశ్మి నుండి రక్షించండి, రక్షిత దుస్తులు ధరించండి, ప్రాంతాన్ని తాకకండి మరియు చర్మాన్ని తేమగా ఉంచండి.',
            'medication': 'సాధారణంగా ఏ మందూ అవసరం లేదు. డాక్టర్ యూరియా ఆధారిత క్రీమ్‌లు లేదా ఇతర టాపికల్ చికిత్సలు సూచించవచ్చు. ఇబ్బందిగా లేదా ఆందోళనకరంగా ఉంటే వృత్తిపర తొలగింపు పరిశీలించవచ్చు.',
            'consultation': 'పెరుగుదల స్వరూపం మారినప్పుడు, నొప్పిగా మారినప్పుడు లేదా మీరు ఆందోళన పడినప్పుడు చర్మ వైద్యుని సంప్రదించండి. వృత్తిపర అంచనా సరైన రోగనిర్ధారణను నిర్ధారిస్తుంది.',
        },
        'Milia': {
            'disease_name': 'మిలియా',
            'description': 'మిలియా చర్మంలో చిక్కుకున్న మృత చర్మ కణాల వల్ల కలిగే చిన్న, తెల్లటి మొటిమలు. ఇవి సాధారణంగా హాని చేయవు మరియు తరచూ అవే మాయమవుతాయి. సౌందర్యపరంగా ఆందోళనకరంగా లేనంత వరకు సాధారణంగా చికిత్స అవసరం లేదు.',
            'home_care': 'అద్భుతమైన పరిశుభ్రత పాటించండి, ప్రభావిత ప్రాంతాలలో భారమైన క్రీమ్‌లు మానుకోండి, తేలికపాటి మాయిశ్చరైజర్ ఉపయోగించండి, సున్నితంగా ఎక్స్‌ఫోలియేట్ చేయండి మరియు మొటిమలను తాకకండి.',
            'medication': 'సాధారణంగా ఏ మందూ అవసరం లేదు. అవసరమైతే, చర్మ వైద్యుడు వృత్తిపరంగా తొలగించవచ్చు. కొన్ని సందర్భాలలో రెటినాయిడ్ క్రీమ్‌లు సహాయపడవచ్చు.',
            'consultation': 'మిలియా అధికంగా, నిరంతరంగా లేదా సౌందర్యపరంగా ఆందోళనకరంగా ఉంటే చర్మ వైద్యుని సంప్రదించండి. అవసరమైతే వృత్తిపర తొలగింపు సురక్షితమైనది మరియు ప్రభావవంతమైనది.',
        },
        'Rosacea': {
            'disease_name': 'రోసేషియా',
            'description': 'రోసేషియా ముఖంపై నిరంతర ఎరుపు మరియు కనిపించే రక్తనాళాలు కలిగించే దీర్ఘకాలిక చర్మ వ్యాధి. ఇది తరచూ వేడి, మసాలా ఆహారం లేదా ఒత్తిడి వల్ల ప్రేరేపించబడుతుంది. నిర్వహణ ట్రిగ్గర్లను గుర్తించడం మరియు నివారించడంపై దృష్టి పెడుతుంది.',
            'home_care': 'వేడి, మసాలా ఆహారం మరియు మద్యం వంటి వ్యక్తిగత ట్రిగ్గర్లను గుర్తించి నివారించండి. సున్నితమైన చర్మ సంరక్షణ ఉత్పత్తులు ఉపయోగించండి, సూర్యరశ్మి నుండి రక్షించుకోండి, ఒత్తిడిని సమర్థవంతంగా నిర్వహించండి మరియు అతి ఉష్ణోగ్రతలు మానుకోండి.',
            'medication': 'నిర్దేశించిన విధంగా టాపికల్ మెట్రోనిడాజోల్ లేదా అజెలైక్ యాసిడ్ ఉపయోగించండి, సల్ఫర్ ఆధారిత ఉత్పత్తులు వేసుకోండి, సిఫార్సు చేయబడినప్పుడు నిర్దేశిత యాంటీబయోటిక్‌లు ఉపయోగించండి, రోజూ సన్‌స్క్రీన్ వేసుకోండి.',
            'consultation': 'సరైన రోగనిర్ధారణ మరియు వ్యక్తిగతీకరించిన చికిత్స ప్రణాళిక కోసం చర్మ వైద్యుని సంప్రదించండి. నిపుణుడు మీ నిర్దిష్ట ట్రిగ్గర్లను గుర్తించడంలో మరియు ప్రభావవంతమైన చికిత్సలను సూచించడంలో సహాయపడగలరు.',
        },
    }
}

SEVERITY_TRANSLATIONS = {
    'hi': {'Mild': 'सामान्य', 'Moderate': 'मध्यम', 'Severe': 'गंभीर', 'Critical': 'अत्यंत गंभीर'},
    'te': {'Mild': 'మృదువైన', 'Moderate': 'మధ్యస్థ', 'Severe': 'తీవ్ర', 'Critical': 'అత్యంత తీవ్ర'},
}

RISK_TRANSLATIONS = {
    'hi': {'Low': 'कम', 'Medium': 'मध्यम', 'High': 'उच्च', 'Critical': 'अत्यंत उच्च'},
    'te': {'Low': 'తక్కువ', 'Medium': 'మధ్యస్థ', 'High': 'అధిక', 'Critical': 'అత్యంత అధిక'},
}

URGENCY_TRANSLATIONS = {
    'hi': {
        'red': 'गंभीर - तुरंत चिकित्सा देखभाल लें',
        'orange': 'उच्च प्राथमिकता - 2-3 दिनों के भीतर',
        'yellow': 'मुलाकात का समय निर्धारित करें - 1-2 सप्ताह के भीतर',
        'green': 'कम जोखिम - नियमित जांच',
    },
    'te': {
        'red': 'తీవ్రం - వెంటనే వైద్య సంరక్షణ తీసుకోండి',
        'orange': 'అధిక ప్రాధాన్యత - 2-3 రోజుల లోపు',
        'yellow': 'సందర్శన షెడ్యూల్ చేయండి - 1-2 వారాల లోపు',
        'green': 'తక్కువ ప్రమాదం - సాధారణ తనిఖీ',
    },
}

PDF_LABELS = {
    'en': {
        'title': 'Skin Disease Detection Report',
        'report_date': 'Report Date',
        'detected_disease': 'Detected Disease',
        'confidence': 'Confidence',
        'severity': 'Severity',
        'risk_level': 'Risk Level',
        'urgency': 'Urgency',
        'medical_recommendation': 'Medical Recommendation',
        'detailed_suggestions': 'Detailed Suggestions',
        'home_care': 'Home Care',
        'medication': 'Medication',
        'consultation': 'Consultation',
        'disclaimer': (
            'DISCLAIMER: This AI analysis is for informational purposes only. '
            'Always consult a licensed healthcare professional for proper diagnosis and treatment.'
        ),
    },
    'hi': {
        'title': 'त्वचा रोग पहचान रिपोर्ट',
        'report_date': 'रिपोर्ट तारीख',
        'detected_disease': 'पहचाना गया रोग',
        'confidence': 'विश्वास',
        'severity': 'गंभीरता',
        'risk_level': 'जोखिम स्तर',
        'urgency': 'तत्कालता',
        'medical_recommendation': 'चिकित्सीय सलाह',
        'detailed_suggestions': 'विस्तृत सुझाव',
        'home_care': 'घरेलू देखभाल',
        'medication': 'दवाई',
        'consultation': 'परामर्श',
        'disclaimer': (
            'अस्वीकरण: यह AI विश्लेषण केवल सूचनात्मक उद्देश्यों के लिए है। '
            'उचित निदान और उपचार के लिए हमेशा एक लाइसेंस प्राप्त स्वास्थ्य देखभाल पेशेवर से परामर्श करें।'
        ),
    },
    'te': {
        'title': 'చర్మ వ్యాధి గుర్తింపు నివేదిక',
        'report_date': 'నివేదిక తేది',
        'detected_disease': 'గుర్తించిన వ్యాధి',
        'confidence': 'నమ్మకం',
        'severity': 'తీవ్రత',
        'risk_level': 'ప్రమాద స్థాయి',
        'urgency': 'అత్యవసరం',
        'medical_recommendation': 'వైద్య సిఫారసు',
        'detailed_suggestions': 'వివరణాత్మక సూచనలు',
        'home_care': 'ఇంటి సంరక్షణ',
        'medication': 'ఔషధం',
        'consultation': 'సంప్రదింపు',
        'disclaimer': (
            'నిరాకరణ: ఈ AI విశ్లేషణ కేవలం సమాచార ప్రయోజనాల కోసం మాత్రమే. '
            'సరైన రోగనిర్ధారణ మరియు చికిత్స కోసం ఎల్లప్పుడూ లైసెన్స్ పొందిన ఆరోగ్య సంరక్షణ నిపుణులను సంప్రదించండి.'
        ),
    },
}

# Unicode font path for Hindi/Telugu PDF rendering
UNICODE_FONT_PATH = '/System/Library/Fonts/Supplemental/Arial Unicode.ttf'
_unicode_font_registered = False


def ensure_unicode_font():
    """Register Arial Unicode TTF for ReportLab non-Latin text rendering."""
    global _unicode_font_registered
    if _unicode_font_registered:
        return True
    if os.path.exists(UNICODE_FONT_PATH):
        try:
            pdfmetrics.registerFont(TTFont('UniFont', UNICODE_FONT_PATH))
            pdfmetrics.registerFont(TTFont('UniFont-Bold', UNICODE_FONT_PATH))
            pdfmetrics.registerFontFamily('UniFont', normal='UniFont', bold='UniFont-Bold')
            _unicode_font_registered = True
            return True
        except Exception as e:
            print(f"⚠️  Unicode font registration failed: {e}")
    return False


def translate_report_data(data, lang):
    """Return a copy of prediction data translated to lang (hi or te)."""
    if lang == 'en' or lang not in MEDICAL_TRANSLATIONS:
        return data

    translated = data.copy()
    disease_key = data.get('disease', 'Acne')
    trans = MEDICAL_TRANSLATIONS[lang].get(disease_key, {})

    if trans:
        translated['disease_name'] = trans.get('disease_name', disease_key)
        description = trans.get('description', data.get('recommendation', ''))
        home_care = trans.get('home_care', '')
        medication = trans.get('medication', '')
        consultation = trans.get('consultation', '')
        translated['recommendation'] = (
            f"{description}\n\n"
            f"{PDF_LABELS[lang]['home_care']}: {home_care}\n\n"
            f"{PDF_LABELS[lang]['medication']}: {medication}\n\n"
            f"{PDF_LABELS[lang]['consultation']}: {consultation}"
        )
        translated['suggestions'] = {
            'home_care': home_care,
            'medication': medication,
            'consultation': consultation,
        }

    sev = data.get('severity', '')
    if sev in SEVERITY_TRANSLATIONS.get(lang, {}):
        translated['severity'] = SEVERITY_TRANSLATIONS[lang][sev]

    risk = data.get('risk_level', '')
    if risk in RISK_TRANSLATIONS.get(lang, {}):
        translated['risk_level'] = RISK_TRANSLATIONS[lang][risk]

    urgency_color = data.get('urgency_color', 'green')
    urgency_map = URGENCY_TRANSLATIONS.get(lang, {})
    if urgency_color in urgency_map:
        translated['urgency_level'] = urgency_map[urgency_color]

    return translated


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
    """Strip emoji and XML-unsafe characters for ReportLab (Latin fonts)."""
    import re
    if not text:
        return ''
    text = re.sub(r'[^\u0000-\uFFFF]', '', text)
    text = re.sub(r'[\U00010000-\U0010FFFF]', '', text)
    text = text.replace('&', '&amp;').replace('<b>', '\x00B\x00').replace('</b>', '\x00/B\x00')
    text = text.replace('<', '&lt;').replace('>', '&gt;')
    text = text.replace('\x00B\x00', '<b>').replace('\x00/B\x00', '</b>')
    return text.strip()


def clean_text_unicode(text):
    """Strip only supplementary-plane emoji; preserve BMP Unicode (Hindi/Telugu)."""
    import re
    if not text:
        return ''
    text = re.sub(r'[\U00010000-\U0010FFFF]', '', text)
    text = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    return text.strip()

@app.route('/api/generate-report', methods=['POST'])
def generate_report():
    """Generate PDF report in the selected download language (en / hi / te)."""
    try:
        data = request.json
        download_lang = data.get('download_language', data.get('language', 'en'))
        # Restrict to supported download languages
        if download_lang not in ('en', 'hi', 'te'):
            download_lang = 'en'

        print(f"Generating PDF report in language: {download_lang}...")

        # Translate report data to the download language
        report_data = translate_report_data(data, download_lang)
        labels = PDF_LABELS[download_lang]

        # Register Unicode font for non-Latin scripts
        use_unicode_font = download_lang != 'en' and ensure_unicode_font()
        base_font = 'UniFont' if use_unicode_font else 'Helvetica'
        bold_font = 'UniFont-Bold' if use_unicode_font else 'Helvetica-Bold'
        cleaner = clean_text_unicode if use_unicode_font else clean_text

        pdf_buffer = io.BytesIO()
        doc = SimpleDocTemplate(pdf_buffer, pagesize=letter,
                                rightMargin=inch, leftMargin=inch,
                                topMargin=inch, bottomMargin=inch)
        styles = getSampleStyleSheet()
        elements = []

        title_style = ParagraphStyle(
            'CustomTitle', parent=styles['Heading1'],
            fontName=bold_font, fontSize=20,
            textColor=colors.HexColor('#0066cc'),
            spaceAfter=20, alignment=1
        )
        heading2_style = ParagraphStyle(
            'Heading2Custom', parent=styles['Heading2'],
            fontName=bold_font, fontSize=14,
            textColor=colors.HexColor('#003366'), spaceAfter=6
        )
        heading3_style = ParagraphStyle(
            'Heading3Custom', parent=styles['Heading3'],
            fontName=bold_font, fontSize=12,
            textColor=colors.HexColor('#004080'), spaceAfter=4
        )
        normal_style = ParagraphStyle(
            'NormalCustom', parent=styles['Normal'],
            fontName=base_font, fontSize=10, leading=14
        )
        disclaimer_style = ParagraphStyle(
            'Disclaimer', parent=styles['Normal'],
            fontName=base_font, fontSize=9,
            textColor=colors.HexColor('#cc0000')
        )

        # Title
        elements.append(Paragraph(cleaner(labels['title']), title_style))
        elements.append(Spacer(1, 0.2 * inch))
        elements.append(Paragraph("<hr/>", styles['Normal']))
        elements.append(Spacer(1, 0.1 * inch))

        # Report date
        elements.append(Paragraph(
            f"{cleaner(labels['report_date'])}: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            normal_style
        ))
        elements.append(Spacer(1, 0.15 * inch))

        # Disease info
        disease_name = cleaner(report_data.get('disease_name', report_data.get('disease', 'N/A')))
        confidence = report_data.get('confidence', 0) * 100
        severity = cleaner(str(report_data.get('severity', 'N/A')))
        risk_level = cleaner(str(report_data.get('risk_level', 'N/A')))
        urgency = cleaner(str(report_data.get('urgency_level', 'N/A')))

        elements.append(Paragraph(
            f"{cleaner(labels['detected_disease'])}: {disease_name}", heading2_style
        ))
        elements.append(Paragraph(
            f"{cleaner(labels['confidence'])}: {confidence:.2f}%", normal_style
        ))
        elements.append(Paragraph(
            f"{cleaner(labels['severity'])}: {severity}", normal_style
        ))
        elements.append(Paragraph(
            f"{cleaner(labels['risk_level'])}: {risk_level}", normal_style
        ))
        elements.append(Paragraph(
            f"{cleaner(labels['urgency'])}: {urgency}", normal_style
        ))
        elements.append(Spacer(1, 0.2 * inch))

        # Medical recommendation
        elements.append(Paragraph(cleaner(labels['medical_recommendation']), heading3_style))
        rec_raw = report_data.get('recommendation', 'N/A')
        for line in rec_raw.split('\n'):
            line = cleaner(line)
            if line:
                elements.append(Paragraph(line, normal_style))
        elements.append(Spacer(1, 0.15 * inch))

        # Detailed suggestions
        suggestions = report_data.get('suggestions', {})
        elements.append(Paragraph(cleaner(labels['detailed_suggestions']), heading3_style))
        for key in ('home_care', 'medication', 'consultation'):
            val = suggestions.get(key)
            if val:
                label_text = cleaner(labels[key])
                val_text = cleaner(val)
                elements.append(Paragraph(f"{label_text}: {val_text}", normal_style))
                elements.append(Spacer(1, 0.05 * inch))
        elements.append(Spacer(1, 0.15 * inch))

        # Disclaimer
        elements.append(Paragraph(cleaner(labels['disclaimer']), disclaimer_style))

        doc.build(elements)
        pdf_buffer.seek(0)

        pdf_base64 = base64.b64encode(pdf_buffer.getvalue()).decode('utf-8')
        lang_suffix = {'en': 'english', 'hi': 'hindi', 'te': 'telugu'}.get(download_lang, download_lang)
        filename = f"skin_disease_report_{lang_suffix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"

        print(f"✓ PDF report generated successfully ({download_lang})\n")

        return jsonify({'pdf': pdf_base64, 'filename': filename})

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