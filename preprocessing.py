import re

SKILLS = [
    "python","java","machine learning","deep learning",
    "nlp","tensorflow","pytorch","sql","docker",
    "aws","react","node","flask","django"
]

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'\+?\d[\d -]{8,}\d', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_skills(text):
    found = []
    for skill in SKILLS:
        if skill in text:
            found.append(skill)
    return found

def text_to_sequence(text, tokenizer, max_len):
    seq = tokenizer.texts_to_sequences([text])
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    return pad_sequences(seq, maxlen=max_len)


def skill_match_score(resume_skills, job_skills):
    if not job_skills:
        return 0.0
    resume_set = set([s.lower() for s in resume_skills])
    job_set = set([s.lower() for s in job_skills])
    matched = resume_set.intersection(job_set)
    return len(matched) / max(1, len(job_set))


def improvement_suggestions(resume_skills, job_skills):
    resume_set = set([s.lower() for s in resume_skills])
    missing = [s for s in job_skills if s.lower() not in resume_set]

    RESOURCE_HINTS = {
        "python": "Practice projects (scripts, automation). Try 'Automate the Boring Stuff' and LeetCode basics.",
        "java": "Follow a course on Java fundamentals and build a small backend service (Spring Boot).",
        "machine learning": "Take an applied ML course (Coursera/fast.ai) and build end-to-end models.",
        "deep learning": "Hands-on with Keras/TensorFlow and small projects: image/text models.",
        "nlp": "Study tokenization, embeddings and transformers; try Hugging Face tutorials.",
        "tensorflow": "Complete TensorFlow Developer Certificate exercises and build a few models.",
        "pytorch": "Follow official PyTorch tutorials and implement models from papers.",
        "sql": "Practice writing queries, joins and window functions on sample datasets.",
        "docker": "Containerize a small app and learn Dockerfile best practices.",
        "aws": "Get hands-on with AWS free tier: EC2, S3, and a simple deployment (Elastic Beanstalk/Lambda).",
        "react": "Build a small SPA and learn component state/hooks; deploy to Netlify/Vercel.",
        "node": "Create a REST API with Express and write basic integration tests.",
        "flask": "Build a small web app with Flask and connect to a database.",
        "django": "Complete Django tutorial and build a CRUD app with auth."
    }

    suggestions = []
    for skill in missing:
        key = skill.lower()
        hint = RESOURCE_HINTS.get(key, "Look for beginner-to-advanced tutorials, build a small project, and add it to your portfolio.")
        suggestions.append((skill, hint))

    return suggestions
