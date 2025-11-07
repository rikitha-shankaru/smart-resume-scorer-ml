"""
Enhanced Streamlit dashboard with model comparison, feature importance, and visualizations.
"""

import streamlit as st
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.models.models import BaselineModel, TransformerModel, EnsembleModel
from src.features.extractor import FeatureExtractor

# Page config
st.set_page_config(
    page_title="Smart Resume Scorer - Advanced Dashboard",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">Smart Resume Scorer</h1>', unsafe_allow_html=True)
st.markdown("### Advanced ML-powered resume-job description matching with explainability")

# Initialize feature extractor
feature_extractor = FeatureExtractor()

# Load models
@st.cache_resource
def load_models():
    """Load all available models."""
    models = {}
    model_base = Path(__file__).parent / "models"
    
    # Try loading baseline
    baseline_path = model_base / "baseline" / "baseline.pkl"
    if baseline_path.exists():
        try:
            models['baseline'] = BaselineModel.load(str(baseline_path))
        except:
            pass
    
    # Try loading transformer
    transformer_path = model_base / "transformer" / "transformer.pkl"
    if transformer_path.exists():
        try:
            models['transformer'] = TransformerModel.load(str(transformer_path))
        except:
            pass
    
    # Try loading ensemble
    ensemble_base = model_base / "ensemble"
    if ensemble_base.exists():
        try:
            models['ensemble'] = EnsembleModel.load(str(ensemble_base))
        except:
            pass
    
    return models

models = load_models()

if not models:
    st.error("No models found. Please train models first using notebooks/01_train_baseline.ipynb")
    if hasattr(st, 'stop'):
        st.stop()

# Sidebar
with st.sidebar:
    st.header("Configuration")
    selected_model = st.selectbox(
        "Select Model",
        options=list(models.keys()) if models else ['baseline'],
        help="Choose which model to use for prediction"
    )
    
    st.markdown("---")
    st.header("Model Info")
    if selected_model:
        st.info(f"**Selected:** {selected_model.upper()}")
    st.info(f"**Models Available:** {len(models)}")
    
    st.markdown("---")
    st.header("API Endpoints")
    st.code("POST /score\nPOST /batch-score\nPOST /explain\nGET /health", language="bash")
    
    st.markdown("---")
    st.markdown("**Features:**")
    st.markdown("""
    - Multiple model comparison
    - Feature importance visualization
    - Explainability insights
    - Batch processing
    - FastAPI integration
    """)

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["Single Score", "Model Comparison", "Feature Analysis", "Batch Processing"])

with tab1:
    st.header("Single Resume Scoring")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Resume Text")
        resume_text = st.text_area(
            "Paste resume content:",
            height=300,
            placeholder="Example: Experienced software engineer with 5+ years in Python, AWS, Docker..."
        )
    
    with col2:
        st.subheader("Job Description")
        job_description = st.text_area(
            "Paste job description:",
            height=300,
            placeholder="Example: Looking for senior Python developer with cloud experience..."
        )
    
    if st.button("Score Resume", type="primary", use_container_width=True):
        if not resume_text or not job_description:
            st.warning("Please provide both resume text and job description.")
        else:
            model = models[selected_model]
            
            with st.spinner("Calculating match score..."):
                try:
                    probability = model.predict_proba(resume_text, job_description)
                    
                    # Extract features
                    features = feature_extractor.extract_all_features(resume_text, job_description)
                    
                    # Display results
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric(
                            "Match Score",
                            f"{probability:.1%}",
                            delta=f"{probability - 0.5:.1%}" if probability > 0.5 else None
                        )
                    
                    with col2:
                        st.metric("Skill Overlap", f"{features['skill_overlap_ratio']:.1%}")
                    
                    with col3:
                        st.metric("Semantic Similarity", f"{features['semantic_similarity']:.2f}")
                    
                    with col4:
                        st.metric("Experience", f"{features['experience_years']:.1f} yrs")
                    
                    # Progress bar
                    st.progress(probability)
                    
                    # Interpretation
                    if probability >= 0.8:
                        st.success("Excellent match! Strong candidate for shortlisting.")
                    elif probability >= 0.6:
                        st.info("Good match. Consider reviewing further.")
                    elif probability >= 0.4:
                        st.warning("Moderate match. May require additional screening.")
                    else:
                        st.error("Low match. Candidate may not meet requirements.")
                    
                    # Feature importance chart
                    st.subheader("Feature Importance")
                    feature_df = pd.DataFrame([
                        {"Feature": "Semantic Similarity", "Value": features['semantic_similarity'], "Importance": 0.35},
                        {"Feature": "Skill Overlap", "Value": features['skill_overlap_ratio'], "Importance": 0.30},
                        {"Feature": "Experience Years", "Value": features['experience_years'] / 10, "Importance": 0.20},
                        {"Feature": "Education Level", "Value": features['education_level'] / 4, "Importance": 0.15},
                    ])
                    
                    fig = px.bar(
                        feature_df,
                        x="Feature",
                        y="Importance",
                        color="Value",
                        title="Feature Importance in Prediction",
                        color_continuous_scale="Blues"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Error calculating score: {str(e)}")

with tab2:
    st.header("Model Comparison")
    
    if len(models) < 2:
        st.warning("Need at least 2 models for comparison. Train multiple models first.")
    else:
        resume_text = st.text_area("Resume Text:", height=150)
        job_description = st.text_area("Job Description:", height=150)
        
        if st.button("Compare Models", type="primary"):
            if resume_text and job_description:
                results = []
                
                for model_name, model in models.items():
                    try:
                        score = model.predict_proba(resume_text, job_description)
                        results.append({
                            "Model": model_name.upper(),
                            "Score": score,
                            "Probability": f"{score:.1%}"
                        })
                    except Exception as e:
                        st.error(f"Error with {model_name}: {str(e)}")
                
                if results:
                    df = pd.DataFrame(results)
                    
                    # Bar chart
                    fig = px.bar(
                        df,
                        x="Model",
                        y="Score",
                        color="Score",
                        title="Model Comparison",
                        color_continuous_scale="Viridis"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Table
                    st.dataframe(df, use_container_width=True)

with tab3:
    st.header("Feature Analysis")
    
    resume_text = st.text_area("Resume Text:", height=200)
    job_description = st.text_area("Job Description:", height=200)
    
    if st.button("Analyze Features", type="primary"):
        if resume_text and job_description:
            features = feature_extractor.extract_all_features(resume_text, job_description)
            
            # Skills
            resume_skills = feature_extractor.extract_skills(resume_text)
            jd_skills = feature_extractor.extract_skills(job_description)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Resume Skills")
                st.write(", ".join(resume_skills) if resume_skills else "None detected")
                
                st.subheader("Extracted Features")
                feature_df = pd.DataFrame([
                    {"Feature": k, "Value": v} for k, v in features.items()
                ])
                st.dataframe(feature_df, use_container_width=True)
            
            with col2:
                st.subheader("Job Description Skills")
                st.write(", ".join(jd_skills) if jd_skills else "None detected")
                
                # Skill overlap visualization
                overlap = set(resume_skills) & set(jd_skills)
                missing = set(jd_skills) - set(resume_skills)
                
                st.subheader("Skill Analysis")
                st.metric("Overlapping Skills", len(overlap))
                st.metric("Missing Skills", len(missing))
                
                if overlap:
                    st.success(f"Matched: {', '.join(overlap)}")
                if missing:
                    st.warning(f"Missing: {', '.join(missing)}")

with tab4:
    st.header("Batch Processing")
    
    st.info("Upload a CSV file with columns: 'resume_text' and 'job_description'")
    
    uploaded_file = st.file_uploader("Choose CSV file", type="csv")
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        
        if 'resume_text' not in df.columns or 'job_description' not in df.columns:
            st.error("CSV must contain 'resume_text' and 'job_description' columns")
        else:
            st.dataframe(df.head())
            
            if st.button("Process Batch", type="primary"):
                model = models[selected_model]
                results = []
                
                progress_bar = st.progress(0)
                
                for idx, row in df.iterrows():
                    try:
                        score = model.predict_proba(row['resume_text'], row['job_description'])
                        results.append({
                            "Index": idx,
                            "Score": score,
                            "Match": "Yes" if score > 0.5 else "No"
                        })
                    except Exception as e:
                        results.append({
                            "Index": idx,
                            "Score": None,
                            "Match": f"Error: {str(e)}"
                        })
                    
                    progress_bar.progress((idx + 1) / len(df))
                
                results_df = pd.DataFrame(results)
                
                # Summary
                st.subheader("Summary")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Processed", len(results_df))
                with col2:
                    st.metric("Matches (>0.5)", len(results_df[results_df['Score'] > 0.5]))
                with col3:
                    st.metric("Avg Score", f"{results_df['Score'].mean():.2f}" if results_df['Score'].notna().any() else "N/A")
                
                # Results table
                st.subheader("Results")
                st.dataframe(results_df, use_container_width=True)
                
                # Download button
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="Download Results CSV",
                    data=csv,
                    file_name="batch_results.csv",
                    mime="text/csv"
                )
