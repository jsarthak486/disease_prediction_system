# ==============================================
# INTERACTIVE HEALTHCARE DIAGNOSTIC SYSTEM
# ==============================================

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# ==============================================
# LOAD DATA
# ==============================================

DATA_PATH = "DATA/Disease_symptom_and_patient_profile_dataset.csv"
df = pd.read_csv(DATA_PATH)

df['Age'] = pd.to_numeric(df['Age'], errors='coerce')

for col in df.columns:
    if pd.api.types.is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].median())
    else:
        df[col] = df[col].fillna(df[col].mode()[0])

# ==============================================
# FEATURE ENGINEERING
# ==============================================

symptoms = ['Fever', 'Cough', 'Fatigue', 'Difficulty Breathing']

for symptom in symptoms:
    df[f'{symptom}_Binary'] = df[symptom].map({'Yes': 1, 'No': 0})

df['Total_Symptoms'] = df[[f'{s}_Binary' for s in symptoms]].sum(axis=1)

def calculate_risk_score(row):
    score = 0
    if row['Blood Pressure'] == 'High':
        score += 3
    elif row['Blood Pressure'] == 'Low':
        score += 1

    if row['Cholesterol Level'] == 'High':
        score += 3
    elif row['Cholesterol Level'] == 'Low':
        score += 1

    if row['Age'] > 40:
        score += 2

    return score

df['Risk_Score'] = df.apply(calculate_risk_score, axis=1)

# ==============================================
# ENCODING
# ==============================================

encoders = {}
categorical_cols = ['Gender', 'Blood Pressure', 'Cholesterol Level']

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

target_encoder = LabelEncoder()
df['Target'] = target_encoder.fit_transform(df['Outcome Variable'])

# ==============================================
# TRAIN MODEL
# ==============================================

feature_columns = [
    'Age', 'Gender', 'Blood Pressure', 'Cholesterol Level',
    'Fever_Binary', 'Cough_Binary', 'Fatigue_Binary',
    'Difficulty Breathing_Binary', 'Total_Symptoms', 'Risk_Score'
]

X = df[feature_columns]
y = df['Target']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ==============================================
# INTERACTIVE USER INPUT
# ==============================================

print("="*60)
print("INTERACTIVE HEALTHCARE DIAGNOSTIC SYSTEM")
print("="*60)

print("\nEnter Patient Information:\n")

age = int(input("Enter Age: "))
gender = input("Enter Gender (Male/Female): ")
bp = input("Blood Pressure (Low/Normal/High): ")
chol = input("Cholesterol Level (Low/Normal/High): ")

print("\nSymptoms (Yes/No):")
fever = input("Do you have Fever? ")
cough = input("Do you have Cough? ")
fatigue = input("Do you have Fatigue? ")
breathing = input("Do you have Difficulty Breathing? ")

symptom_map = {'Yes':1, 'No':0}

fever_b = symptom_map.get(fever,0)
cough_b = symptom_map.get(cough,0)
fatigue_b = symptom_map.get(fatigue,0)
breathing_b = symptom_map.get(breathing,0)

total_symptoms = fever_b + cough_b + fatigue_b + breathing_b

risk_score = 0
if bp == "High": risk_score += 3
elif bp == "Low": risk_score += 1
if chol == "High": risk_score += 3
elif chol == "Low": risk_score += 1
if age > 40: risk_score += 2

gender_enc = encoders['Gender'].transform([gender])[0]
bp_enc = encoders['Blood Pressure'].transform([bp])[0]
chol_enc = encoders['Cholesterol Level'].transform([chol])[0]

input_data = np.array([[age, gender_enc, bp_enc, chol_enc,
                        fever_b, cough_b, fatigue_b, breathing_b,
                        total_symptoms, risk_score]])

input_scaled = scaler.transform(input_data)

prediction = model.predict(input_scaled)[0]
prediction_label = target_encoder.inverse_transform([prediction])[0]

# ==============================================
# GENERATE REPORT
# ==============================================

print("\n" + "="*60)
print("COMPREHENSIVE HEALTH ASSESSMENT REPORT")
print("="*60)

print(f"\nPatient Profile:")
print(f"Age: {age} | Gender: {gender}")
print(f"Blood Pressure: {bp} | Cholesterol: {chol}")

print("\nSymptoms Analysis:")
active_symptoms = []
if fever_b: active_symptoms.append("Fever")
if cough_b: active_symptoms.append("Cough")
if fatigue_b: active_symptoms.append("Fatigue")
if breathing_b: active_symptoms.append("Difficulty Breathing")

if active_symptoms:
    for s in active_symptoms:
        print("•", s)
else:
    print("No active symptoms.")

print("\nHealth Assessment:")
print(f"Model Prediction: {prediction_label}")

severity_score = total_symptoms * 2 + risk_score
print(f"Severity Score: {severity_score}/10")

if severity_score >= 7:
    print("Severity Level: Severe")
    print("Medical Advice: Seek immediate medical attention.")
elif severity_score >= 4:
    print("Severity Level: Moderate")
    print("Medical Advice: Consult a doctor soon.")
else:
    print("Severity Level: Mild")
    print("Medical Advice: Monitor symptoms and rest.")

# ==============================================
# CONDITION IDENTIFICATION (Rule-Based)
# ==============================================

print("\nLikely Condition Analysis:")

condition = "General Health Concern"
classification = "Not Classified"
typical_severity = "Mild"

if cough_b and breathing_b:
    condition = "Asthma"
    classification = "Chronic Respiratory Condition"
    typical_severity = "Moderate to Severe"

elif fever_b and cough_b:
    condition = "Common Cold"
    classification = "Acute Respiratory Infection"
    typical_severity = "Mild to Moderate"

elif fever_b and fatigue_b:
    condition = "Viral Infection"
    classification = "Infectious Disease"
    typical_severity = "Moderate"

print(f"Condition: {condition}")
print(f"Classification: {classification}")
print(f"Typical Severity: {typical_severity}")

print("\nRisk Factors:")
if risk_score > 4:
    print("• Elevated health risk detected")
if total_symptoms >= 3:
    print("• Multiple symptoms present")

print("\nThank you for using the Healthcare Diagnostic System.")
print("="*60)
