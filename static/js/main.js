// ============================================================================
// GLOBAL VARIABLES
// ============================================================================

let currentResult = null;
let predictionHistory = [];
let currentLanguage = 'en';
let downloadLanguage = 'en';
let TRANSLATIONS = {};

// ============================================================================
// INITIALIZATION
// ============================================================================

document.addEventListener('DOMContentLoaded', () => {
    console.log("✓ Page loaded");
    initializeEventListeners();
    loadTranslations();
    loadPredictionHistory();
    initializeDarkMode();
});

// ============================================================================
// EVENT LISTENERS
// ============================================================================

function initializeEventListeners() {
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    const uploadBtn = document.getElementById('uploadBtn');
    const clearImageBtn = document.getElementById('clearImageBtn');
    const darkModeToggle = document.getElementById('darkModeToggle');
    const languageSelector = document.getElementById('languageSelector');
    const downloadReportBtn = document.getElementById('downloadReportBtn');
    const newAnalysisBtn = document.getElementById('newAnalysisBtn');

    if (uploadArea) {
        uploadArea.addEventListener('click', () => fileInput.click());
        
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.style.borderColor = 'var(--secondary-color)';
        });
        
        uploadArea.addEventListener('dragleave', () => {
            uploadArea.style.borderColor = 'var(--primary-color)';
        });
        
        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            if (e.dataTransfer.files.length > 0) {
                handleFileSelect(e.dataTransfer.files[0]);
            }
        });
    }

    if (fileInput) fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) handleFileSelect(e.target.files[0]);
    });

    if (clearImageBtn) clearImageBtn.addEventListener('click', clearImage);
    if (uploadBtn) uploadBtn.addEventListener('click', analyzeImage);
    if (darkModeToggle) darkModeToggle.addEventListener('click', toggleDarkMode);
    if (languageSelector) languageSelector.addEventListener('change', (e) => changeLanguage(e.target.value));
    if (downloadReportBtn) downloadReportBtn.addEventListener('click', downloadReport);
    if (newAnalysisBtn) newAnalysisBtn.addEventListener('click', resetAnalysis);
}

// ============================================================================
// FILE HANDLING
// ============================================================================

function handleFileSelect(file) {
    console.log("📸 File selected:", file.name);
    
    if (!file.type.startsWith('image/')) {
        alert('Please select an image file');
        return;
    }

    const reader = new FileReader();
    reader.onload = (e) => {
        const preview = document.getElementById('imagePreview');
        const previewImage = document.getElementById('previewImage');
        const uploadBtn = document.getElementById('uploadBtn');

        if (preview && previewImage && uploadBtn) {
            previewImage.src = e.target.result;
            preview.style.display = 'block';
            uploadBtn.style.display = 'inline-flex';
            uploadBtn.disabled = false;
        }
    };
    reader.readAsDataURL(file);
}

function clearImage() {
    document.getElementById('fileInput').value = '';
    const preview = document.getElementById('imagePreview');
    const uploadBtn = document.getElementById('uploadBtn');
    if (preview) preview.style.display = 'none';
    if (uploadBtn) uploadBtn.style.display = 'none';
}

// ============================================================================
// IMAGE ANALYSIS
// ============================================================================

async function analyzeImage() {
    const fileInput = document.getElementById('fileInput');
    const uploadBtn = document.getElementById('uploadBtn');
    const uploadBtnText = document.getElementById('uploadBtnText');
    const uploadLoader = document.getElementById('uploadLoader');

    if (!fileInput || fileInput.files.length === 0) {
        alert('Please select an image');
        return;
    }

    const formData = new FormData();
    formData.append('file', fileInput.files[0]);
    formData.append('language', currentLanguage);

    if (uploadBtn) uploadBtn.disabled = true;
    if (uploadBtnText) uploadBtnText.style.display = 'none';
    if (uploadLoader) uploadLoader.style.display = 'inline-block';

    console.log("🚀 Uploading image...");

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();
        console.log("Response:", data);

        if (!response.ok) {
            alert('Error: ' + (data.error || 'Analysis failed'));
            return;
        }

        currentResult = data;
        console.log("✓ Result received:", currentResult);
        
        addToPredictionHistory(data);
        displayResults(data);

        const uploadSection = document.querySelector('.upload-section');
        const resultsSection = document.getElementById('resultsSection');
        
        if (uploadSection) uploadSection.style.display = 'none';
        if (resultsSection) {
            resultsSection.style.display = 'block';
            resultsSection.scrollIntoView({ behavior: 'smooth' });
        }

    } catch (error) {
        console.error('❌ Error:', error);
        alert('Error: ' + error.message);
    } finally {
        if (uploadBtn) uploadBtn.disabled = false;
        if (uploadBtnText) uploadBtnText.style.display = 'inline';
        if (uploadLoader) uploadLoader.style.display = 'none';
    }
}

// ============================================================================
// DISPLAY RESULTS - FULLY TRANSLATED
// ============================================================================

function displayResults(result) {
    console.log("📊 Displaying results:", result);

    try {
        const lang = TRANSLATIONS[currentLanguage];
        if (!lang) {
            console.error("Language not found:", currentLanguage);
            return;
        }

        // Disease title - TRANSLATE
        const diseaseTitle = document.getElementById('diseaseTitle');
        if (diseaseTitle) {
            let translatedDisease = result.disease || 'Unknown';
            
            if (lang.diseaseNames && lang.diseaseNames[result.disease]) {
                translatedDisease = lang.diseaseNames[result.disease];
            }
            
            diseaseTitle.textContent = translatedDisease;
            console.log("✓ Set disease title to:", translatedDisease);
        }

        // Severity badge
        const severityBadge = document.getElementById('severityBadge');
        if (severityBadge) {
            severityBadge.textContent = result.severity || 'N/A';
            severityBadge.className = 'severity-badge ' + (result.severity ? result.severity.toLowerCase() : '');
        }

        // Risk badge
        const riskBadge = document.getElementById('riskBadge');
        if (riskBadge) {
            riskBadge.textContent = result.risk_level || 'N/A';
            riskBadge.className = 'risk-badge ' + (result.risk_level ? result.risk_level.toLowerCase() : '');
        }

        // URGENCY BADGE - Color coded
        const resultBadge = document.getElementById('resultBadge');
        if (resultBadge && result.urgency_level) {
            resultBadge.textContent = result.urgency_level;
            resultBadge.style.backgroundColor = getUrgencyColor(result.urgency_color);
            resultBadge.style.color = result.urgency_color === 'green' ? '#333' : 'white';
            resultBadge.style.fontWeight = 'bold';
            resultBadge.style.padding = '12px 20px';
            resultBadge.style.borderRadius = '25px';
            resultBadge.style.fontSize = '16px';
        }

        // URGENCY INDICATOR
        const urgencyIndicator = document.getElementById('urgencyIndicator');
        const urgencyMessage = document.getElementById('urgencyMessage');
        const urgencyDays = document.getElementById('urgencyDays');
        
        if (urgencyIndicator && urgencyMessage && urgencyDays && lang.urgencyDetails) {
            const colorKey = result.urgency_color || 'green';
            const detailText = lang.urgencyDetails[colorKey] || 'Consult a healthcare professional';
            
            urgencyMessage.textContent = result.urgency_level || 'No urgent action required';
            urgencyDays.innerHTML = `<strong>${detailText}</strong>`;
            
            // Style the urgency indicator
            urgencyIndicator.style.backgroundColor = getUrgencyColorBg(result.urgency_color);
            urgencyIndicator.style.borderLeft = `5px solid ${getUrgencyColor(result.urgency_color)}`;
            urgencyIndicator.style.display = 'block';
        }

        // NATURAL LANGUAGE RECOMMENDATION
        const explanationText = document.getElementById('explanationText');
        if (explanationText && result.recommendation) {
            explanationText.innerHTML = result.recommendation.replace(/\n/g, '<br>');
            explanationText.style.whiteSpace = 'pre-wrap';
            explanationText.style.lineHeight = '1.8';
        }

        // Suggestions
        updateSuggestions(result.suggestions || {});

        // Top predictions
        if (result.top_3_predictions) {
            updateTopPredictions(result.top_3_predictions);
        }

        console.log("✓ All results displayed");

    } catch (error) {
        console.error("❌ Error displaying results:", error);
    }
}

function getUrgencyColor(colorName) {
    const colorMap = {
        'red': '#ff3333',
        'orange': '#ff8c00',
        'yellow': '#ffd700',
        'green': '#6bcf7f'
    };
    return colorMap[colorName] || '#ffd700';
}

function getUrgencyColorBg(colorName) {
    const colorMap = {
        'red': 'rgba(255, 51, 51, 0.1)',
        'orange': 'rgba(255, 140, 0, 0.1)',
        'yellow': 'rgba(255, 215, 0, 0.1)',
        'green': 'rgba(107, 207, 127, 0.1)'
    };
    return colorMap[colorName] || 'rgba(255, 215, 0, 0.1)';
}

// ============================================================================
// UPDATE COMPONENTS - FULLY TRANSLATED
// ============================================================================

function updateSuggestions(suggestions) {
    console.log("Updating suggestions:", suggestions);

    const items = {
        'home_care': 'homeCareItem',
        'medication': 'medicationItem',
        'consultation': 'consultationItem'
    };

    for (const [key, itemId] of Object.entries(items)) {
        const textId = key + 'Text';
        const text = document.getElementById(textId);
        const item = document.getElementById(itemId);
        
        if (suggestions[key]) {
            if (text) text.textContent = suggestions[key];
            if (item) item.style.display = 'flex';
        } else {
            if (item) item.style.display = 'none';
        }
    }
}

function updateTopPredictions(predictions) {
    const container = document.getElementById('predictionsContainer');
    if (!container) return;

    container.innerHTML = '';
    const lang = TRANSLATIONS[currentLanguage];
    
    predictions.forEach((pred, index) => {
        const item = document.createElement('div');
        item.className = 'prediction-item';
        
        let translatedDisease = pred.disease || 'N/A';
        
        if (lang && lang.diseaseNames && lang.diseaseNames[pred.disease]) {
            translatedDisease = lang.diseaseNames[pred.disease];
        }
        
        item.innerHTML = `
            <div class="prediction-disease">#${index + 1}</div>
            <div class="prediction-disease">${translatedDisease}</div>
            <div class="prediction-confidence">${((pred.confidence || 0) * 100).toFixed(1)}%</div>
        `;
        container.appendChild(item);
    });
}

// ============================================================================
// DOWNLOAD LANGUAGE SELECTION
// ============================================================================

function setDownloadLang(lang, btn) {
    downloadLanguage = lang;
    const btns = document.querySelectorAll('#downloadLangBtns .lang-pill');
    btns.forEach(b => b.classList.remove('active'));
    if (btn) btn.classList.add('active');
    console.log('Download language set to:', lang);
}

// ============================================================================
// PDF DOWNLOAD
// ============================================================================

async function downloadReport() {
    if (!currentResult) {
        alert('No results to download');
        return;
    }

    console.log(`📄 Generating PDF in ${downloadLanguage}...`);

    const btn = document.getElementById('downloadReportBtn');
    const origText = btn ? btn.innerHTML : '';
    if (btn) btn.innerHTML = '⏳ Generating...';

    try {
        const response = await fetch('/api/generate-report', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                ...currentResult,
                language: currentLanguage,
                download_language: downloadLanguage
            })
        });

        const data = await response.json();

        if (!response.ok) {
            alert('Error: ' + (data.error || 'PDF generation failed'));
            return;
        }

        // Decode and download
        const binaryString = atob(data.pdf);
        const bytes = new Uint8Array(binaryString.length);
        for (let i = 0; i < binaryString.length; i++) {
            bytes[i] = binaryString.charCodeAt(i);
        }
        const blob = new Blob([bytes], { type: 'application/pdf' });

        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = data.filename || 'report.pdf';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        window.URL.revokeObjectURL(url);

        console.log("✓ PDF downloaded");

    } catch (error) {
        console.error('❌ Error:', error);
        alert('Error: ' + error.message);
    } finally {
        if (btn) btn.innerHTML = origText;
    }
}

// ============================================================================
// NAVIGATION
// ============================================================================

function resetAnalysis() {
    document.getElementById('resultsSection').style.display = 'none';
    const uploadSection = document.querySelector('.upload-section');
    if (uploadSection) uploadSection.style.display = 'block';
    clearImage();
    currentResult = null;
    uploadSection.scrollIntoView({ behavior: 'smooth' });
}

// ============================================================================
// HISTORY - FULLY TRANSLATED
// ============================================================================

function addToPredictionHistory(result) {
    const item = {
        disease: result.disease,
        confidence: result.confidence,
        severity: result.severity,
        timestamp: new Date().toLocaleString()
    };

    predictionHistory.unshift(item);
    if (predictionHistory.length > 10) predictionHistory.pop();

    savePredictionHistory();
    updateHistoryDisplay();
}

function savePredictionHistory() {
    localStorage.setItem('predictionHistory', JSON.stringify(predictionHistory));
}

function loadPredictionHistory() {
    const saved = localStorage.getItem('predictionHistory');
    if (saved) {
        try {
            predictionHistory = JSON.parse(saved);
            updateHistoryDisplay();
        } catch (e) {
            console.error('Error loading history:', e);
        }
    }
}

function updateHistoryDisplay() {
    const container = document.getElementById('historyContainer');
    if (!container) return;

    const lang = TRANSLATIONS[currentLanguage];
    container.innerHTML = '';
    
    if (predictionHistory.length === 0) {
        const noPredText = document.getElementById('noPredictionsText');
        if (noPredText && lang && lang.noPredictions) {
            container.innerHTML = `<p>${lang.noPredictions}</p>`;
        } else {
            container.innerHTML = '<p>No predictions yet</p>';
        }
        return;
    }

    predictionHistory.forEach((item) => {
        const div = document.createElement('div');
        div.className = 'history-item';
        
        let translatedDisease = item.disease;
        if (lang && lang.diseaseNames && lang.diseaseNames[item.disease]) {
            translatedDisease = lang.diseaseNames[item.disease];
        }
        
        div.innerHTML = `
            <div class="history-disease">${translatedDisease}</div>
            <div>${((item.confidence || 0) * 100).toFixed(1)}% - ${item.severity || 'N/A'}</div>
            <div class="history-time">${item.timestamp}</div>
        `;
        container.appendChild(div);
    });
}

// ============================================================================
// LANGUAGE & THEME
// ============================================================================

function changeLanguage(lang) {
    console.log("🌐 Language changed to:", lang);
    currentLanguage = lang;
    localStorage.setItem('selectedLanguage', lang);
    updateUILabels();
    
    if (currentResult) {
        displayResults(currentResult);
    }
}

function toggleDarkMode() {
    document.body.classList.toggle('dark-mode');
    localStorage.setItem('darkMode', document.body.classList.contains('dark-mode'));
}

function initializeDarkMode() {
    const saved = localStorage.getItem('darkMode');
    if (saved === 'true') {
        document.body.classList.add('dark-mode');
    }

    const savedLang = localStorage.getItem('selectedLanguage');
    if (savedLang) {
        currentLanguage = savedLang;
        const selector = document.getElementById('languageSelector');
        if (selector) selector.value = savedLang;
    }
}

// ============================================================================
// TRANSLATIONS - COMPREHENSIVE UPDATE
// ============================================================================

async function loadTranslations() {
    console.log("📚 Loading translations...");
    try {
        const response = await fetch('/api/translations');
        if (response.ok) {
            TRANSLATIONS = await response.json();
            console.log("✓ Translations loaded successfully");
            console.log("Available languages:", Object.keys(TRANSLATIONS));
            updateUILabels();
        } else {
            console.error('Failed to load translations:', response.statusText);
        }
    } catch (error) {
        console.error('Error loading translations:', error);
    }
}

function updateUILabels() {
    const lang = TRANSLATIONS[currentLanguage];
    
    if (!lang) {
        console.error("Language not found:", currentLanguage);
        return;
    }

    console.log("Updating all UI labels for language:", currentLanguage);

    // Navbar
    const navbarTitle = document.getElementById('navbarTitle');
    if (navbarTitle && lang.navbarTitle) navbarTitle.textContent = lang.navbarTitle;

    // Upload Section
    const uploadTitle = document.getElementById('uploadTitle');
    if (uploadTitle && lang.uploadTitle) uploadTitle.textContent = lang.uploadTitle;

    const uploadSubtitle = document.getElementById('uploadSubtitle');
    if (uploadSubtitle && lang.uploadSubtitle) uploadSubtitle.textContent = lang.uploadSubtitle;

    const uploadPlaceholder = document.getElementById('uploadPlaceholder');
    if (uploadPlaceholder && lang.uploadPlaceholder) uploadPlaceholder.textContent = lang.uploadPlaceholder;

    const uploadSupported = document.getElementById('uploadSupported');
    if (uploadSupported && lang.uploadSupported) uploadSupported.textContent = lang.uploadSupported;

    const uploadBtnText = document.getElementById('uploadBtnText');
    if (uploadBtnText && lang.analyzeBtn) uploadBtnText.textContent = lang.analyzeBtn.replace('🚀 ', '');

    const clearBtnText = document.getElementById('clearBtnText');
    if (clearBtnText && lang.clearBtn) clearBtnText.textContent = lang.clearBtn.replace('❌ ', '');

    // Results Labels
    const labelMap = {
        'label_severity': 'severity',
        'label_risk': 'riskLevel',
        'label_topPredictions': 'topPredictions',
        'label_gradcam': 'gradcam',
        'label_explanation': 'explanation',
        'label_suggestions': 'suggestions',
        'label_homeCare': 'homeCare',
        'label_medication': 'medication',
        'label_consultation': 'consultation',
        'label_downloadReport': 'downloadReport',
        'label_newAnalysis': 'newAnalysis',
        'label_history': 'history'
    };

    for (const [elementId, langKey] of Object.entries(labelMap)) {
        const elem = document.getElementById(elementId);
        if (elem && lang[langKey]) {
            // Remove emoji and just use text
            const text = lang[langKey].replace(/^[🏠💊👨‍⚕️📥🔄📜]+\s?/, '');
            elem.textContent = text;
        }
    }

    // Disclaimer
    const disclaimerText = document.getElementById('disclaimerText');
    if (disclaimerText && lang.disclaimer) {
        disclaimerText.textContent = lang.disclaimer;
    }

    // No Predictions Text
    const noPredictionsText = document.getElementById('noPredictionsText');
    if (noPredictionsText && lang.noPredictions) {
        noPredictionsText.textContent = lang.noPredictions;
    }

    console.log("✓ All UI labels updated");
}