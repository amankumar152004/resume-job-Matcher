import streamlit as st
import pickle
from tensorflow.keras.models import load_model
from resume_parser import extract_text_from_pdf
from preprocessing import (
    clean_text,
    extract_skills,
    skill_match_score,
    text_to_sequence,
    improvement_suggestions,
)
from model import MAX_LEN
import os
import traceback
from model import build_model

st.set_page_config(page_title="Resume–Job Matcher")

st.title("📄 Smart Resume–Job Matching System")

def _load_model_safe():
    keras_path = "resume_match_model.keras"
    h5_path = "resume_match_model.h5"

    if os.path.exists(keras_path):
        try:
            return load_model(keras_path, compile=False)
        except Exception:
            load_err = traceback.format_exc()
    else:
        load_err = None

    if os.path.exists(h5_path):
        try:
            m = build_model()
            m.load_weights(h5_path)
            return m
        except Exception:
            load_err = (load_err or "") + "\n" + traceback.format_exc()

    raise RuntimeError(
        "Failed to load model. Tried: resume_match_model.keras and resume_match_model.h5. "
        "See inner exception for details:\n" + (load_err or "no inner exception")
    )

try:
    model = _load_model_safe()
except Exception as e:
    model = None
    st.error("Model load failed: " + str(e))

tokenizer = None
try:
    tokenizer = pickle.load(open("tokenizer.pkl","rb"))
except Exception as e:
    st.error("Failed to load tokenizer.pkl: " + str(e))

st.sidebar.header("Controls")
semantic_weight = st.sidebar.slider("Semantic weight", 0.0, 1.0, 0.7, 0.05)
st.sidebar.markdown("---")
st.sidebar.header("System status")
if model is None:
    st.sidebar.error("Model: not loaded")
else:
    st.sidebar.success("Model: loaded")

if tokenizer is None:
    st.sidebar.error("Tokenizer: not loaded")
else:
    st.sidebar.success("Tokenizer: loaded")

st.sidebar.markdown("---")
st.sidebar.markdown("Tips:\n- Upload a clear PDF resume.\n- Paste a job description.\n- Adjust semantic weight to tune the final score.")

resume_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

sample_jobs = {
    "Custom": "",
    "Data Scientist (NLP)": "Looking for a Data Scientist with experience in Python, NLP, machine learning, and TensorFlow.",
    "Backend Java Engineer": "We need a backend engineer skilled in Java, Spring, SQL, and cloud deployment.",
    "Frontend React Developer": "Frontend developer experienced with React, JavaScript, and modern frontend tooling."
}

sample_choice = st.selectbox("Or pick a sample job description", list(sample_jobs.keys()))
if sample_choice != "Custom":
    job_desc = st.text_area("Paste Job Description", value=sample_jobs[sample_choice], height=150)
else:
    job_desc = st.text_area("Paste Job Description", height=150)

if st.button("Match"):
    if resume_file and job_desc:
        with open("temp.pdf","wb") as f:
            f.write(resume_file.read())

        resume_text = extract_text_from_pdf("temp.pdf")
        resume_clean = clean_text(resume_text)
        job_clean = clean_text(job_desc)

        resume_skills = extract_skills(resume_clean)
        job_skills = extract_skills(job_clean)

        if tokenizer is None:
            st.error("Tokenizer not loaded. Cannot compute semantic similarity. Please ensure `tokenizer.pkl` exists.")
            r_seq = None
            j_seq = None
        else:
            r_seq = text_to_sequence(resume_clean, tokenizer, MAX_LEN)
            j_seq = text_to_sequence(job_clean, tokenizer, MAX_LEN)

        if model is None or r_seq is None or j_seq is None:
            semantic_score = 0.0
            if model is None:
                st.warning(
                    "Semantic model unavailable. The app will still compute a skill-based score, "
                    "but semantic similarity (ML model) is disabled.\n"
                    "To fix: ensure `resume_match_model.keras` or `resume_match_model.h5` exists and is compatible with this TensorFlow/Keras version."
                )
        else:
            try:
                semantic_score = float(model.predict([r_seq, j_seq])[0][0])
            except Exception as e:
                semantic_score = 0.0
                st.error("Error during model prediction: " + str(e))

        skill_score = skill_match_score(resume_skills, job_skills)

        final_score = 0.7 * semantic_score + 0.3 * skill_score

        st.subheader("📊 ATS Scoring Breakdown")
        values = [semantic_score * 100, skill_score * 100]
        try:
            import matplotlib.pyplot as plt

            labels = ["Semantic", "Skill"]
            fig, ax = plt.subplots()
            bars = ax.bar(labels, values, color=["#4e79a7", "#f28e2b"])
            ax.set_ylim(0, 100)
            ax.set_ylabel("Score (%)")
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 1, f"{val:.1f}%", ha="center")
            st.pyplot(fig)
        except Exception:
            st.write(f"Semantic: {values[0]:.1f}%")
            st.progress(min(100, max(0, values[0])) / 100)
            st.write(f"Skill: {values[1]:.1f}%")
            st.progress(min(100, max(0, values[1])) / 100)

        st.write(f"**Semantic Match (Bi-LSTM):** {round(semantic_score*100,2)}%")
        st.write(f"**Skill Match Score:** {round(skill_score*100,2)}%")
        st.write(f"### ✅ Final ATS Match Score: {round(final_score*100,2)}%")

        matched_skills = list(set(resume_skills).intersection(set(job_skills)))
        st.write("**Matched Skills:**", matched_skills)

        suggestions = improvement_suggestions(resume_skills, job_skills)
        if suggestions:
            st.subheader("🛠️ Skills to Improve / Learn")
            for skill, hint in suggestions:
                st.markdown(f"- **{skill}** — {hint}")
        else:
            st.success("Great match! No immediate skill gaps detected.")
    else:
        st.warning("Please upload resume and enter job description.")
