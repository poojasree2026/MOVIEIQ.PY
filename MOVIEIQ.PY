import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import ast

# Page Configuration
st.set_page_config(page_title="MovieIQ Dashboard", page_icon="🎬", layout="wide")

st.title("🎬 MovieIQ: Success Prediction & Analysis Dashboard")
st.write("Explore movie data, statistical test findings, and predict movie success interactively using Machine Learning!")

# --- DATA LOADING & CACHING ---
@st.cache_data
def load_data():
    df = pd.read_csv('movies.csv') 
    
    # Success column creation
    df['success'] = df['vote_average'].apply(lambda x: 'Yes' if x >= 7.0 else 'No')
    
    # Genre extraction
    def extract_genre(genre_data):
        if isinstance(genre_data, str):
            genre_data = ast.literal_eval(genre_data)
        if isinstance(genre_data, list) and len(genre_data) > 0:
            return genre_data[0]['name']
        return 'Unknown'
    
    col_found = 'generes' if 'generes' in df.columns else ('genres' if 'genres' in df.columns else 'genre')
    if col_found in df.columns:
        df['genre_name'] = df[col_found].apply(extract_genre)
    else:
        df['genre_name'] = 'Unknown'
        
    return df

df = load_data()

# --- SIDEBAR FILTERS ---
st.sidebar.header("🔍 Filter Options")
unique_genres = ['All'] + sorted(df['genre_name'].unique().tolist())
selected_genre = st.sidebar.selectbox("Select Genre", unique_genres)

min_vote = st.sidebar.slider("Minimum Vote Average", float(df['vote_average'].min()), float(df['vote_average'].max()), 6.0)

# Apply filters
filtered_df = df[df['vote_average'] >= min_vote]
if selected_genre != 'All':
    filtered_df = filtered_df[filtered_df['genre_name'] == selected_genre]

st.sidebar.markdown(f"**Filtered Movies Count:** {len(filtered_df)}")

# --- VISUALS & EDA SECTION ---
st.header("📊 Exploratory Data Analysis & Visuals")
col1, col2 = st.columns(2)

with col1:
    st.subheader("Movie Success Distribution")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(x='success', data=filtered_df, palette='Set2', ax=ax)
    st.pyplot(fig)

with col2:
    st.subheader("Popularity vs Vote Average")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.scatterplot(x='vote_average', y='popularity', data=filtered_df, alpha=0.5, ax=ax)
    st.pyplot(fig)

# --- MODEL TRAINING & PREDICTION SECTION ---
st.header("🤖 Predict Movie Success")

features_to_drop = ['success', 'genre_name', 'title', 'original_title', 'revenue', 'generes', 'genres', 'genre']
X_columns = [col for col in df.columns if col not in features_to_drop and df[col].dtype in ['int64', 'float64']]
X = df[X_columns].fillna(0)
y = df['success']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# User Input Form for Prediction
with st.form("prediction_form"):
    st.write("Enter movie parameters to predict success:")
    user_inputs = []
    
    cols_input = st.columns(len(X_columns))
    for i, col_name in enumerate(X_columns):
        with cols_input[i]:
            val = st.number_input(f"{col_name}", value=float(df[col_name].mean()))
            user_inputs.append(val)
            
    submit_button = st.form_submit_button(label="Predict Success")
    
    if submit_button:
        prediction = rf_model.predict([user_inputs])
        if prediction[0] == 'Yes':
            st.success("🎉 Prediction: This movie is likely to be a **SUCCESS** (Hit)!")
        else:
            st.error("⚠️ Prediction: This movie is likely to be **UNSUCCESSFUL** (Flop).")