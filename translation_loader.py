"""
Translation Loader - Loads translations from CSV file
"""

import pandas as pd
import os

class TranslationLoader:
    """
    Loads all translations from CSV file
    Simple, clean, and easy to manage
    """
    
    def __init__(self, csv_file='translations.csv'):
        """Initialize and load translations from CSV"""
        self.csv_file = csv_file
        self.data = None
        self.load_csv()
    
    def load_csv(self):
        """Load CSV file"""
        try:
            self.data = pd.read_csv(self.csv_file, encoding='latin1')  # Windows encoding
            print(f"✓ Translations loaded from {self.csv_file}")
            print(f"✓ Total rows: {len(self.data)}")
        except Exception as e:
            print(f"❌ Error loading CSV: {e}")
            raise
    
    def get_translation(self, disease, content_type, language):
        """Get translation for specific disease, content type, and language"""
        try:
            result = self.data[
                (self.data['disease'] == disease) &
                (self.data['content_type'] == content_type)
            ]
            
            if result.empty:
                return None
            
            value = result[language].values[0]
            return value if pd.notna(value) else None
        except Exception as e:
            print(f"Error getting translation: {e}")
            return None
    
    def get_disease_name(self, disease, language):
        """Get disease name translation"""
        return self.get_translation(disease, 'disease_name', language)
    
    def get_severity(self, severity, language):
        """Get severity translation"""
        return self.get_translation(severity, 'severity_level', language)
    
    def get_risk_level(self, risk, language):
        """Get risk level translation"""
        return self.get_translation(risk, 'risk_level', language)
    
    def get_description(self, disease, language):
        """Get disease description"""
        return self.get_translation(disease, 'description', language)
    
    def get_home_care(self, disease, language):
        """Get home care recommendation"""
        return self.get_translation(disease, 'home_care', language)
    
    def get_medication(self, disease, language):
        """Get medication recommendation"""
        return self.get_translation(disease, 'medication', language)
    
    def get_consultation(self, disease, language):
        """Get consultation recommendation"""
        return self.get_translation(disease, 'consultation', language)
    
    def translate_response(self, response, target_language):
        """Translate entire response"""
        if target_language == 'en':
            return response
        
        translated = response.copy()
        
        print(f"\n{'='*70}")
        print(f"🌐 TRANSLATING TO {target_language.upper()}")
        print(f"{'='*70}\n")
        
        disease = translated.get('disease', 'Acne')
        
        # Translate disease name
        disease_name = self.get_disease_name(disease, target_language)
        if disease_name:
            translated['disease_name'] = disease_name
            print(f"✓ Disease name translated")
        
        # Translate severity
        severity = translated.get('severity')
        if severity:
            sev_trans = self.get_severity(severity, target_language)
            if sev_trans:
                translated['severity'] = sev_trans
                print(f"✓ Severity translated")
        
        # Translate risk level
        risk = translated.get('risk_level')
        if risk:
            risk_trans = self.get_risk_level(risk, target_language)
            if risk_trans:
                translated['risk_level'] = risk_trans
                print(f"✓ Risk level translated")
        
        # Translate urgency level (preserve emoji)
        if 'urgency_level' in translated:
            parts = translated['urgency_level'].split(' ', 1)
            emoji = parts[0]
            text = parts[1] if len(parts) > 1 else translated['urgency_level']
            
            # Create urgency translation key
            if 'CRITICAL' in text:
                key = 'CRITICAL - SEEK IMMEDIATE CARE'
            elif 'HIGH' in text:
                key = 'HIGH PRIORITY - WITHIN 2-3 DAYS'
            elif 'SCHEDULE' in text:
                key = 'SCHEDULE VISIT - WITHIN 1-2 WEEKS'
            else:
                key = 'LOW RISK - ROUTINE CHECKUP'
            
            urgency_trans = self.get_translation(key, 'urgency_level', target_language)
            if urgency_trans is None:
                urgency_trans = self.get_translation(key, 'risk_level', target_language)
            
            if urgency_trans:
                translated['urgency_level'] = f"{emoji} {urgency_trans}"
            
            print(f"✓ Urgency level translated")
        
        # Build recommendation from parts
        description = self.get_description(disease, target_language)
        home_care = self.get_home_care(disease, target_language)
        medication = self.get_medication(disease, target_language)
        consultation = self.get_consultation(disease, target_language)
        
        if all([description, home_care, medication, consultation]):
            translated['recommendation'] = f"{description}\n\nHome Care: {home_care}\n\nMedication: {medication}\n\nConsultation: {consultation}"
            print(f"✓ Recommendation translated")
        
        # Translate suggestions
        if 'suggestions' in translated:
            translated['suggestions'] = {
                'home_care': home_care or translated['suggestions'].get('home_care', ''),
                'medication': medication or translated['suggestions'].get('medication', ''),
                'consultation': consultation or translated['suggestions'].get('consultation', '')
            }
            print(f"✓ Suggestions translated")
        
        # Translate disease names in predictions
        if 'top_3_predictions' in translated:
            for pred in translated['top_3_predictions']:
                if 'disease' in pred:
                    pred_name = self.get_disease_name(pred['disease'], target_language)
                    if pred_name:
                        pred['disease_name'] = pred_name
            print(f"✓ Predictions translated")
        
        print(f"\n{'='*70}")
        print(f"✅ TRANSLATION COMPLETE")
        print(f"{'='*70}\n")
        
        return translated

# Create global instance
translation_loader = TranslationLoader()