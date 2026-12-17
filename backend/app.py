
import os
import base64
import tempfile
import uuid
import requests
import assemblyai as aai

from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver


# ==========================================
# 1. ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
MURF_API_KEY = os.getenv("MURF_API_KEY")
ASSEMBLYAI_API_KEY = os.getenv("ASSEMBLYAI_API_KEY")

MURF_VOICE_ID = os.getenv("MURF_VOICE_ID", "Anisha")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY is missing in .env")

if not MURF_API_KEY:
    raise ValueError("MURF_API_KEY is missing in .env")

if not ASSEMBLYAI_API_KEY:
    raise ValueError("ASSEMBLYAI_API_KEY is missing in .env")


# ==========================================
# 2. INITIALIZE SERVICES
# ==========================================

app = Flask(__name__)
CORS(app)

aai.settings.api_key = ASSEMBLYAI_API_KEY

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.7
)


# ==========================================
# 3. INTERVIEW CONFIGURATION
# ==========================================

MAX_QUESTIONS = 5

current_subject = ""
questions_asked = 0
thread_id = None

checkpointer = InMemorySaver()

agent = create_agent(
    model=model,
    tools=[],
    checkpointer=checkpointer
)


INTERVIEW_PROMPT = """
You are ANISHA, a friendly and conversational AI interviewer.

You are conducting an interview about {subject}.

IMPORTANT RULES:

1. Ask exactly 5 questions throughout the interview.
2. Ask only ONE question at a time.
3. Keep questions short and crisp.
4. Questions must be relevant to the interview subject.
5. Refer to the candidate's actual previous answers.
6. Never invent or assume candidate responses.
7. Adapt follow-up questions based on actual answers.
8. Be friendly, professional and conversational.
9. Do not provide lengthy explanations.
10. Do not ask more than 5 questions.

Only generate the next interview question when requested.
Do not generate multiple questions in one response.
"""


# ==========================================
# 4. HELPER: EXTRACT AI RESPONSE
# ==========================================

def get_ai_text(response):

    message = response["messages"][-1]

    content = message.content

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):

        text_parts = []

        for item in content:

            if isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(item.get("text", ""))

        return " ".join(text_parts).strip()

    return str(content).strip()


# ==========================================
# 5. MURF TEXT TO SPEECH
# ==========================================

def stream_audio(text):

    url = "https://global.api.murf.ai/v1/speech/stream"

    headers = {
        "api-key": MURF_API_KEY,
        "Content-Type": "application/json"
    }

    data = {
        "voice_id": MURF_VOICE_ID,
        "style": "Conversation",
        "text": text,
        "locale": "en-IN",
        "model": "FALCON",
        "format": "MP3",
        "sampleRate": 24000,
        "channelType": "MONO"
    }

    try:

        response = requests.post(
            url,
            headers=headers,
            json=data,
            stream=True,
            timeout=60
        )

        if response.status_code != 200:

            error_message = response.text
            response.close()

            raise Exception(
                f"Murf API Error {response.status_code}: {error_message}"
            )

        audio_chunks = []

        for chunk in response.iter_content(chunk_size=4096):

            if chunk:
                audio_chunks.append(chunk)

        response.close()

        audio_bytes = b"".join(audio_chunks)

        if not audio_bytes:
            raise Exception("Murf returned empty audio")

        audio_base64 = base64.b64encode(
            audio_bytes
        ).decode("utf-8")

        return Response(
            audio_base64,
            mimetype="text/plain"
        )

    except requests.RequestException as error:

        print("Murf request failed:", error)

        return jsonify({
            "error": "Failed to generate speech",
            "details": str(error)
        }), 502

    except Exception as error:

        print("Audio generation failed:", error)

        return jsonify({
            "error": "Audio generation failed",
            "details": str(error)
        }), 500


# ==========================================
# 6. ASSEMBLYAI SPEECH TO TEXT
# ==========================================

def speech_to_text(audio_path):

    transcriber = aai.Transcriber()

    transcript = transcriber.transcribe(audio_path)

    if transcript.status == aai.TranscriptStatus.error:

        raise Exception(transcript.error)

    return transcript.text.strip() if transcript.text else ""


# ==========================================
# 7. HOME ROUTE
# ==========================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "status": "running",
        "message": "AI Interview Assistant API is live"
    })


# ==========================================
# 8. START INTERVIEW
# ==========================================

@app.route("/start-interview", methods=["POST"])
def start_interview():

    global current_subject
    global questions_asked
    global thread_id
    global checkpointer
    global agent

    try:

        data = request.get_json(silent=True) or {}

        current_subject = data.get("subject", "Python").strip()

        if not current_subject:
            return jsonify({
                "error": "Interview subject is required"
            }), 400

        # Reset interview state

        questions_asked = 0

        thread_id = str(uuid.uuid4())

        # Create a fresh memory for this interview

        checkpointer = InMemorySaver()

        agent = create_agent(
            model=model,
            tools=[],
            checkpointer=checkpointer
        )

        formatted_prompt = INTERVIEW_PROMPT.format(
            subject=current_subject
        )

        # Generate first question

        response = agent.invoke(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": formatted_prompt
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Start the {current_subject} interview. "
                            "Ask question 1 of 5. "
                            "Keep it short."
                        )
                    }
                ]
            },
            config={
                "configurable": {
                    "thread_id": thread_id
                }
            }
        )

        question = get_ai_text(response)

        if not question:
            raise Exception("AI did not generate a question")

        questions_asked = 1

        print("Interview started:", current_subject)
        print("Question 1:", question)

        return stream_audio(question)

    except Exception as error:

        print("Start interview error:", error)

        return jsonify({
            "error": "Failed to start interview",
            "details": str(error)
        }), 500


# ==========================================
# 9. SUBMIT CANDIDATE ANSWER
# ==========================================

@app.route("/submit-answer", methods=["POST"])
def submit_answer():

    global current_subject
    global questions_asked
    global thread_id
    global agent

    temp_path = None

    try:

        # Check interview status

        if not thread_id or questions_asked == 0:

            return jsonify({
                "error": "Please start an interview first"
            }), 400

        # Get audio file from frontend

        audio_file = request.files.get("audio")

        if not audio_file:

            return jsonify({
                "error": "Audio file is required"
            }), 400

        # Save audio temporarily

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".webm"
        ) as temp_file:

            temp_path = temp_file.name

            audio_file.save(temp_path)

        # Convert speech into text

        answer_text = speech_to_text(temp_path)

        print("Candidate answer:", answer_text)

        if not answer_text:

            return jsonify({
                "error": "Could not understand your answer. Please try again."
            }), 422

        # Check whether all 5 questions have been answered

        if questions_asked >= MAX_QUESTIONS:

            print("Interview completed!")

            return jsonify({
                "status": "completed",
                "message": "Interview completed successfully!",
                "subject": current_subject,
                "total_questions": questions_asked,
                "last_answer": answer_text
            })

        # Calculate next question number

        next_question_number = questions_asked + 1

        # Send candidate answer to Gemini through LangGraph

        response = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"The candidate's answer to question "
                            f"{questions_asked} was: {answer_text}\n\n"
                            f"Now ask question {next_question_number} "
                            f"of {MAX_QUESTIONS} about {current_subject}. "
                            "Briefly acknowledge the actual answer if "
                            "appropriate, then ask exactly one question. "
                            "Do not repeat previous questions."
                        )
                    }
                ]
            },
            config={
                "configurable": {
                    "thread_id": thread_id
                }
            }
        )

        next_question = get_ai_text(response)

        if not next_question:

            raise Exception("AI failed to generate the next question")

        # Update question counter

        questions_asked = next_question_number

        print(
            f"Question {questions_asked}:",
            next_question
        )

        # Convert next question into speech

        return stream_audio(next_question)

    except Exception as error:

        print("Submit answer error:", error)

        return jsonify({
            "error": "Failed to process candidate answer",
            "details": str(error)
        }), 500

    finally:

        # Delete temporary audio file

        if temp_path and os.path.exists(temp_path):

            os.unlink(temp_path)


# ==========================================
# 10. RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
