import streamlit as st
import pandas as pd
import joblib

# File paths
raw_data_path = 'data.csv'
final_data_path = 'FinalData.csv'
model_path = 'random_forest_model.pkl'
data_before_le_path = 'data_before_le.csv'

# Load data and model
data = pd.read_csv(raw_data_path)
final_data = pd.read_csv(final_data_path)
data_before_le = pd.read_csv(data_before_le_path)

with open(model_path, 'rb') as file:
    model = joblib.load(file)

# Load pre-trained LabelEncoders
encoder_paths = {
    "Street_Name": "le_Street_Name.pkl",
    "Primary_Type": "le_primary_type",
    "Location_Description": "le_location_description",
    "IUCR": "le_iucr.pkl",
    "FBI_Code": "le_fbi_code.pkl",
   # "Block_Number": "le_Block_Number.pkl"
}

label_encoders = {key: joblib.load(path) for key, path in encoder_paths.items()}

# Extract unique values for dropdowns
primary_types = data['Primary Type'].unique()
location_descriptions = data['Location Description'].unique()
street_names = data_before_le['Street_Name'].unique()
#block_numbers = final_data['Block_Number'].unique()
fbi_codes = data['FBI Code'].unique()
iucr_values = data['IUCR'].unique()

# Severity mapping
severity_by_type = {
    'HOMICIDE': 5, 'CRIMINAL SEXUAL ASSAULT': 5, 'KIDNAPPING': 5,
    'HUMAN TRAFFICKING': 5, 'SEX OFFENSE': 5, 'OFFENSE INVOLVING CHILDREN': 5,
    'ROBBERY': 4, 'THEFT': 4, 'BATTERY': 4, 'ARSON': 4, 'WEAPONS VIOLATION': 4,
    'ASSAULT': 3, 'BURGLARY': 3, 'MOTOR VEHICLE THEFT': 3, 'NARCOTICS': 3,
    'DECEPTIVE PRACTICE': 3, 'INTIMIDATION': 3, 'STALKING': 3,
    'CRIMINAL DAMAGE': 2, 'CRIMINAL TRESPASS': 2, 'INTERFERENCE WITH PUBLIC OFFICER': 2,
    'LIQUOR LAW VIOLATION': 2, 'PUBLIC PEACE VIOLATION': 2,
    'OTHER NARCOTIC VIOLATION': 2, 'OBSCENITY': 2, 'GAMBLING': 2,
    'CONCEALED CARRY LICENSE VIOLATION': 2, 'PROSTITUTION': 2, 'PUBLIC INDECENCY': 2,
    'OTHER OFFENSE': 1, 'NON-CRIMINAL': 1,
}

# Day and Month mappings
days_of_week = ['Friday', 'Saturday', 'Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday']
months_of_year = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']

day_of_week_map = {day: idx for idx, day in enumerate(days_of_week)}
month_map = {month: idx + 1 for idx, month in enumerate(months_of_year)}

# Streamlit App
st.title("Crime Prediction Model")

st.header("Input Features")

# Dropdowns for user input
primary_type_input = st.selectbox("Primary Type", primary_types)
location_description_input = st.selectbox("Location Description", location_descriptions)
fbi_code_input = st.selectbox("FBI Code", fbi_codes)
iucr_input = st.selectbox("IUCR", iucr_values)
#block_number_input = st.selectbox("Block Number", block_numbers)
street_name_input = st.selectbox("Street Name", street_names)

# Day and Month input
day_input = st.selectbox("Day of the Week", days_of_week)
month_input = st.selectbox("Month", months_of_year)

# Encode inputs using loaded LabelEncoders
def transform_input(encoder, value, feature_name):
    try:
        return encoder.transform([value])[0]
    except ValueError:
        st.warning(f"Invalid input for {feature_name}: {value}.")
        return -1  # Placeholder for unknown values

primary_type_encoded = transform_input(label_encoders['Primary_Type'], primary_type_input, "Primary Type")
location_description_encoded = transform_input(label_encoders['Location_Description'], location_description_input, "Location Description")
fbi_code_encoded = transform_input(label_encoders['FBI_Code'], fbi_code_input, "FBI Code")
iucr_encoded = transform_input(label_encoders['IUCR'], iucr_input, "IUCR")
#block_number_encoded = transform_input(label_encoders['Block_Number'], block_number_input, "Block Number")
street_name_encoded = transform_input(label_encoders['Street_Name'], street_name_input, "Street Name")

# Calculate Severity Score
severity_score = severity_by_type.get(primary_type_input, 1)

# Convert Day and Month to numerical values
month = month_map[month_input]
day_of_week = day_of_week_map[day_input]

# Automatically determine if it's a weekend
is_weekend = 1 if day_of_week in [1, 2] else 0

# Inputs for remaining features
hour = st.number_input("Hour", min_value=0, max_value=23, step=1)
longitude = st.number_input("Longitude")
latitude = st.number_input("Latitude")
x_coordinate = st.number_input("X Coordinate")
y_coordinate = st.number_input("Y Coordinate")
street_name_mean = final_data['Street_Name'].mean()
beat = st.number_input("Beat", min_value=0, step=1)
community_area = st.number_input("Community Area", min_value=0, step=1)
ward = st.number_input("Ward", min_value=0, step=1)
domestic = st.selectbox("Domestic", [True, False])

# Convert domestic to numerical value
domestic_encoded = 1 if domestic else 0

# Display encoded inputs and derived features
st.subheader("Encoded Inputs and Derived Features")
st.write(f"Primary Type Encoded: {primary_type_encoded}")
st.write(f"Location Description Encoded: {location_description_encoded}")
st.write(f"FBI Code Encoded: {fbi_code_encoded}")
st.write(f"IUCR Encoded: {iucr_encoded}")
#st.write(f"Block Number Encoded: {block_number_encoded}")
st.write(f"Street Name Encoded: {street_name_encoded}")
st.write(f"Severity Score: {severity_score}")
st.write(f"Day of Week: {day_of_week} (Mapped from {day_input})")
st.write(f"Month: {month} (Mapped from {month_input})")
st.write(f"Is Weekend: {is_weekend}")

# Prepare features for prediction
features = [
    iucr_encoded, fbi_code_encoded, primary_type_encoded,
    location_description_encoded, 
    #block_number_encoded,
    street_name_encoded,
    severity_score, x_coordinate, longitude, day_of_week, latitude, 
    y_coordinate, hour, street_name_mean, month, beat, is_weekend, 
    community_area, ward, domestic_encoded
]

# Model Prediction Button
if st.button("Predict"):
    # Get the predicted probabilities
    prediction_proba = model.predict_proba([features])[0]

    # Probability of arrest (positive class)
    arrest_prob = prediction_proba[1]

    # Display the probability for arrest
    st.subheader("Prediction Result")
    
    # Display the probability of arrest
    st.write(f"Probability of Arrest: {arrest_prob * 100:.2f}%")
    
    # Display the actual prediction based on arrest probability
    if arrest_prob > 0.5:
        st.markdown(
            f"<div style='background-color: #28a745; color: white; padding: 10px; border-radius: 15px; text-align: center;'>Prediction: Arrest</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"<div style='background-color: #dc3545; color: white; padding: 10px; border-radius: 15px; text-align: center;'>Prediction: No Arrest</div>",
            unsafe_allow_html=True
        )
