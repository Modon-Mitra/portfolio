from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle, os

# Q&A knowledge base about Abhijeet
qa_pairs = [
    # Identity
    ("who are you", "I'm Abhijeet Sengupta — an MCA graduate now pursuing an MTech in Data Science at BP Poddar Institute of Management and Technology, Kolkata. I specialize in AI systems, healthcare NLP, quantum cryptography, and Android development."),
    ("what is your name", "My name is Abhijeet Sengupta. I'm an AI/security developer and MTech Data Science student based in Kolkata, India."),
    ("where are you from", "I'm from Sodepur, Kolkata, West Bengal, India."),
    ("tell me about yourself", "I'm Abhijeet Sengupta, passionate about building intelligent and secure systems. I've created a UK-registered cryptographic algorithm, an AI-powered women safety app called SurakshaAI, and MediSense AI, a healthcare decision support system."),

    # Education
    ("what are you studying", "I'm pursuing an MTech in Data Science (2026-2028) at BP Poddar Institute of Management and Technology, Kolkata. I completed my MCA there with a CGPA of 8.03."),
    ("what is your educational background", "I completed my BCA at Narula Institute of Technology (CGPA 8.10, 2021-2024), then my MCA at BP Poddar Institute of Management and Technology (CGPA 8.03, 2024-2026). I'm now pursuing an MTech in Data Science there."),
    ("what college do you go to", "I study at BP Poddar Institute of Management and Technology, Kolkata, where I finished my MCA and am now doing an MTech in Data Science."),

    # Projects
    ("what projects have you built", "I've built four major projects: a Hybrid QKD-PQC cryptographic algorithm (UK Design No: 6505034), SurakshaAI (a women safety Android app), MediSense AI (a BioClinicalBERT healthcare decision support system), and a Unified AI Energy Management System using LangGraph."),
    ("tell me about surakshaai", "SurakshaAI is an AI-powered women safety and emergency response system I built for Android. It uses multi-agent AI architecture to detect threats, trigger smart SOS, share live location, collect evidence, and provide emotional support — all automatically with minimal user interaction. It uses Java, TensorFlow Lite, Firebase, Claude API, and Google Maps."),
    ("what is the quantum cryptography project", "It's a Hybrid QKD-PQC cryptographic algorithm that combines Quantum Key Distribution and Post-Quantum Cryptography to secure communication against quantum-era threats. It was simulated using Qiskit and is officially registered as UK Design No: 6505034."),
    ("tell me about medisense ai", "MediSense AI is an AI-powered healthcare decision support system. It uses BioClinicalBERT to predict possible diseases from symptoms, shows the top three predictions with confidence scores, and gives medicine information with age-based dosage guidance. It supports voice input with OpenAI Whisper and audio summaries with gTTS, and runs on FastAPI with PostgreSQL."),
    ("what is medisense", "MediSense AI is my healthcare decision support web app. It predicts likely diseases from user-reported symptoms using BioClinicalBERT, with NLP-based symptom extraction, voice input, and audio summaries."),
    ("do you have any healthcare or nlp project", "Yes, MediSense AI. It uses BioClinicalBERT and Hugging Face Transformers for symptom-to-disease prediction, with Whisper for voice input and gTTS for spoken results."),
    ("do you know nlp or transformers", "Yes. In MediSense AI I used BioClinicalBERT with PyTorch and Hugging Face Transformers for clinical symptom understanding and disease prediction."),
    ("what is the energy management project", "The Unified AI Energy Management System is a web platform with 6 specialized AI agents built using LangGraph and Gemini API. The agents handle energy generation, storage, distribution, consumption, maintenance, and pricing, with real-time weather integration."),

    # Skills
    ("what are your technical skills", "My key skills include Python, JavaScript, Java for Android, PyTorch and Hugging Face Transformers (BioClinicalBERT), Multi-Agent AI with LangGraph, Quantum Cryptography with Qiskit, Firebase, FastAPI, PostgreSQL, and REST API integration."),
    ("do you know python", "Yes! Python is one of my strongest languages. I use it for AI development, backend systems with FastAPI, ML model training, and quantum computing simulations with Qiskit."),
    ("do you know android development", "Yes, I've built SurakshaAI — a full-featured Android app in Java using the Android SDK, Jetpack components, TensorFlow Lite, Firebase, and Google Maps Platform."),
    ("what ai technologies do you know", "I work with Multi-Agent AI using LangGraph, TensorFlow Lite for mobile ML, Claude API, Groq API, Gemini API, and I have academic exposure to fundamental ML concepts."),
    ("do you know quantum computing", "Yes! I've implemented a Hybrid QKD-PQC cryptographic algorithm simulated on Qiskit. My work has been registered as a UK Intellectual Property Design — it's one of my most unique achievements."),

    # Achievements
    ("what are your achievements", "My top achievements include: 1) A UK Registered Design for my Hybrid QKD-PQC cryptographic algorithm (Design No: 6505034), 2) Building SurakshaAI — a production-ready AI safety platform, 3) Completing BCA with an SGPA of 8.10."),
    ("do you have any patents or registrations", "Yes! My Hybrid QKD-PQC Cryptographic Algorithm is registered as UK Design No: 6505034 with the UK Intellectual Property Office. This is one of my proudest achievements."),

    # Contact
    ("how can i contact you", "You can reach me at abhijeetsengupta30@gmail.com or call +91 8583879579. You can also connect with me on LinkedIn: linkedin.com/in/aviijit-sengupta-3714b125b/"),
    ("what is your email", "My email is abhijeetsengupta30@gmail.com — feel free to reach out!"),
    ("what is your phone number", "You can reach me at +91 8583879579."),
    ("are you available for work", "Yes! I'm actively looking for entry-level opportunities in software development, AI systems, or cybersecurity. Feel free to get in touch at abhijeetsengupta30@gmail.com"),

    # Interests
    ("what are your hobbies", "Outside of coding, I enjoy driving cars and nature photography. I find that photography trains my eye for detail, which helps in UI design too!"),
    ("what languages do you speak", "I speak Bengali (native), Hindi, and English fluently."),
]

questions = [p[0] for p in qa_pairs]
answers = [p[1] for p in qa_pairs]

vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=5000)
question_vectors = vectorizer.fit_transform(questions)

os.makedirs('saved_models', exist_ok=True)
with open('saved_models/chatbot.pkl', 'wb') as f:
    pickle.dump({
        'vectorizer': vectorizer,
        'question_vectors': question_vectors,
        'answers': answers,
        'questions': questions,
    }, f)

print("✅ Chatbot model saved!")

# Test
def ask(question, threshold=0.15):
    vec = vectorizer.transform([question.lower()])
    sims = cosine_similarity(vec, question_vectors)[0]
    best_idx = sims.argmax()
    if sims[best_idx] < threshold:
        return "I'm not sure about that yet! You can ask Abhijeet directly at abhijeetsengupta30@gmail.com"
    return answers[best_idx]

tests = ["Tell me about SurakshaAI", "What skills do you have?", "How can I hire you?"]
for t in tests:
    print(f"\n  Q: {t}\n  A: {ask(t)[:80]}...")