from ml.services.predictor import predict

patient = {
    "Age": 25,
    "Gender": "Male",
    "Location": "Urban",
    "Socioeconomic Status": "Middle",
    "Water Source Type": "Tap",
    "Sanitation Facilities": "Proper",
    "Hand Hygiene": "Yes",
    "Consumption of Street Food": "No",
    "Fever Duration (Days)": 6,
    "Gastrointestinal Symptoms": "Abdominal Pain",
    "Neurological Symptoms": "Headache",
    "Skin Manifestations": "No",
    "White Blood Cell Count": 7500,
    "Platelet Count": 250000,
    "Blood Culture Result": "Negative",
    "Widal Test": "Low O & H Antibody",
    "Typhidot Test": "Negative",
    "Typhoid Vaccination Status": "Received",
    "Previous History of Typhoid": "No",
    "Weather Condition": "Moderate",
    "Ongoing Infection in Society": "No Outbreak",
}

result = predict(patient)

print(result)