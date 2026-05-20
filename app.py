from flask import Flask, render_template, request, jsonify, session
from flask_session import Session
import re, random, pandas as pd, numpy as np, csv, warnings, os
from sklearn import preprocessing
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from difflib import get_close_matches

warnings.filterwarnings("ignore", category=DeprecationWarning)
app = Flask(__name__)
app.secret_key = "final_exam_v3_multimodal"
app.config["SESSION_TYPE"] = "filesystem"
Session(app)

# ------------------ Load Data ------------------
training = pd.read_csv('Data/Training.csv')
testing = pd.read_csv('Data/Testing.csv')
training.columns = training.columns.str.replace(r"\.\d+$", "", regex=True)
testing.columns  = testing.columns.str.replace(r"\.\d+$", "", regex=True)
training = training.loc[:, ~training.columns.duplicated()]
testing  = testing.loc[:, ~testing.columns.duplicated()]
cols = training.columns[:-1]
x = training[cols]
y = training['prognosis']
le = preprocessing.LabelEncoder()
y = le.fit_transform(y)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=42)
model = RandomForestClassifier(n_estimators=300, random_state=42)
model.fit(x_train, y_train)

severityDictionary, description_list, precautionDictionary = {}, {}, {}
symptoms_dict = {symptom: idx for idx, symptom in enumerate(x)}

# MEDICAL KEYWORDS & GROUPING
VALID_MEDICAL_KEYWORDS = set()
for s in cols:
    VALID_MEDICAL_KEYWORDS.update(s.split('_'))

SYMPTOM_GROUPS = {
    "eye": ["itching", "watering_from_eyes", "redness_of_eyes", "blurred_and_distorted_vision"],
    "skin": ["itching", "skin_rash", "nodal_skin_eruptions", "dischromic_patches", "pus_filled_pimples", "blackheads", "scurring", "peeling_skin"],
    "gut": ["stomach_pain", "acidity", "vomiting", "nausea", "constipation", "diarrhea", "abdominal_pain", "indigestion"],
    "respiratory": ["continuous_sneezing", "shivering", "cough", "breathlessness", "phlegm", "throat_irritation", "runny_nose"]
}

def getDescription():
    with open('MasterData/symptom_Description.csv') as csv_file:
        for row in csv.reader(csv_file):
            description_list[row[0]] = row[1]

def getSeverityDict():
    with open('MasterData/symptom_severity.csv') as csv_file:
        for row in csv.reader(csv_file):
            try: severityDictionary[row[0]] = int(row[1])
            except: pass

def getprecautionDict():
    with open('MasterData/symptom_precaution.csv') as csv_file:
        for row in csv.reader(csv_file):
            precautionDictionary[row[0]] = [row[1], row[2], row[3], row[4]]

getSeverityDict(); getDescription(); getprecautionDict()

symptom_synonyms = {
    "stomach ache":"stomach_pain","belly pain":"stomach_pain","tummy pain":"stomach_pain",
    "loose motion":"diarrhea","motions":"diarrhea","high temperature":"fever",
    "temperature":"fever","feaver":"fever","coughing":"cough","throat pain":"sore_throat",
    "cold":"chills","breathing issue":"breathlessness","shortness of breath":"breathlessness"
}

def is_input_relevant(user_msg):
    words = re.findall(r"\w+", user_msg.lower())
    return any(word in VALID_MEDICAL_KEYWORDS for word in words)

def extract_symptoms(user_input, all_symptoms):
    extracted = []
    text = user_input.lower().replace("-", " ")
    for phrase, mapped in symptom_synonyms.items():
        if phrase in text: extracted.append(mapped)
    for symptom in all_symptoms:
        if symptom.replace("_"," ") in text: extracted.append(symptom)
    words = re.findall(r"\w+", text)
    for word in words:
        close = get_close_matches(word, [s.replace("_"," ") for s in all_symptoms], n=1, cutoff=0.8)
        if close:
            for sym in all_symptoms:
                if sym.replace("_"," ") == close[0]:
                    extracted.append(sym)
    return list(set(extracted))

def predict_disease(symptoms_list):
    input_vector = np.zeros(len(symptoms_dict))
    for symptom in symptoms_list:
        if symptom in symptoms_dict:
            input_vector[symptoms_dict[symptom]] = 1
    pred_proba = model.predict_proba([input_vector])[0]
    pred_class = np.argmax(pred_proba)
    disease = le.inverse_transform([pred_class])[0]
    confidence = round(pred_proba[pred_class]*100,2)
    return disease, confidence

@app.route('/')
def index():
    session.clear()
    session['step'] = 'welcome'
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_msg = request.json.get('message', '').strip()
    step = session.get('step', 'welcome')

    if step == 'welcome':
        session['step'] = 'name'
        return jsonify(reply="👋 Welcome! I am your AI Health Assistant. What is your **name**?")
    
    elif step == 'name':
        if len(user_msg) < 2 or any(char.isdigit() for char in user_msg):
            return jsonify(reply="❌ Please enter a valid name.")
        session['name'] = user_msg
        session['step'] = 'age'
        return jsonify(reply=f"Hello {user_msg}! How **old** are you?")
    
    elif step == 'age':
        if not user_msg.isdigit() or not (1 <= int(user_msg) <= 115):
            return jsonify(reply="❌ Please enter a numeric age between 1 and 115.")
        session['age'] = user_msg
        session['step'] = 'gender'
        return jsonify(reply="What is your **gender**? (Male/Female/Other)")
    
    elif step == 'gender':
        session['gender'] = user_msg
        session['step'] = 'symptoms'
        return jsonify(reply="👉 Please describe your **symptoms** clearly (e.g., 'I have a fever and headache')")

    elif step == 'symptoms':
        if not is_input_relevant(user_msg):
            return jsonify(reply="🤔 I don't recognize those as medical symptoms. Please describe a physical issue.")
        symptoms_list = extract_symptoms(user_msg, cols)
        if not symptoms_list:
            return jsonify(reply="❌ I need specific symptoms to diagnose. Please try again.")
        session['symptoms'] = symptoms_list
        disease, conf = predict_disease(symptoms_list)
        session['pred_disease'] = disease
        session['step'] = 'days'
        return jsonify(reply=f"✅ Noted: **{', '.join(symptoms_list).replace('_',' ')}**.\n👉 For how many **days** have you had this?")

    elif step == 'days':
        if not any(char.isdigit() for char in user_msg) and "day" not in user_msg.lower():
            return jsonify(reply="❌ Invalid input. Please tell me exactly how many days (e.g., '3 days').")
        session['days'] = user_msg
        session['step'] = 'severity'
        return jsonify(reply="On a scale of **1 to 10**, how severe is the discomfort?")

    elif step == 'severity':
        clean_val = re.sub("[^0-9]", "", user_msg)
        if not clean_val or not (1 <= int(clean_val) <= 10):
            return jsonify(reply="❌ Please provide a numeric rating between 1 and 10.")
        session['severity'] = user_msg
        session['step'] = 'family'
        return jsonify(reply="Any **family history** of similar illnesses? (Yes/No)")

    elif step == 'family':
        session['family'] = user_msg
        disease = session['pred_disease']
        disease_symptoms = list(training[training['prognosis'] == disease].iloc[0][:-1].index[
            training[training['prognosis'] == disease].iloc[0][:-1] == 1
        ])
        session['disease_syms'] = disease_symptoms
        session['ask_index'] = 0
        session['step'] = 'guided'
        return ask_next_symptom()

    elif step == 'guided':
        idx = session['ask_index'] - 1
        if user_msg.lower() in ['yes', 'y']:
            session['symptoms'].append(session['disease_syms'][idx])
        elif user_msg.lower() not in ['no', 'n']:
             return jsonify(reply="❌ Please answer with **Yes** or **No**.")
        return ask_next_symptom()

    return final_prediction()

def ask_next_symptom():
    i = session['ask_index']
    ds = session['disease_syms']
    user_initial_syms = session.get('symptoms', [])
    
    # Contextual Filtering: Prioritize symptoms in the same anatomical group
    active_groups = []
    for sym in user_initial_syms:
        for group, sym_list in SYMPTOM_GROUPS.items():
            if any(word in sym for word in sym_list): active_groups.append(group)
    
    if i < len(ds) and i < 6: # Ask max 6 follow up questions
        next_sym = ds[i]
        session['ask_index'] += 1
        
        # Check relevance
        is_relevant = any(any(word in next_sym for word in SYMPTOM_GROUPS[g]) for g in active_groups) if active_groups else True
        
        if not is_relevant and i < (len(ds) - 1):
            return ask_next_symptom() # Skip irrelevant anatomy
            
        return jsonify(reply=f"👉 Do you also experience **{next_sym.replace('_',' ')}**? (Yes/No)")
    else:
        return final_prediction()

def final_prediction():
    disease, conf = predict_disease(session['symptoms'])
    about = description_list.get(disease, 'Consult a professional.')
    precautions = precautionDictionary.get(disease, ["Consult a healthcare provider."])
    reply = (f"🩺 **Diagnosis:** {disease}\n"
             f"📈 **Confidence:** {conf}%\n"
             f"📖 **Description:** {about}\n\n"
             f"🛡️ **Precautions:**\n" + "\n".join([f"- {p}" for p in precautions if str(p) != 'nan']))
    session['step'] = 'welcome' 
    return jsonify(reply=reply)

if __name__ == '__main__':
    app.run(debug=True)