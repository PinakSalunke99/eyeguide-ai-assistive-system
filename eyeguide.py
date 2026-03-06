import subprocess
import speech_recognition as sr
import time
import logging
import os
import base64
import cv2  # OpenCV for capturing images
from enum import Enum
from PIL import Image
from openai import OpenAI

# --- Configuration ---
TRIGGER_PHRASE = "guide me"
STOP_PHRASE = "terminate"
COMMAND_KEYWORDS = {"describe", "capture", "what", "who", "where", "when", "why"}  
IMAGE_FILE = "captured_image.jpg"
LISTENING_DURATION = 10
PAUSE_THRESHOLD = 1
ENERGY_THRESHOLD = 4000
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")  # Replace with your OpenAI API key

# --- Logging Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- State Management ---
class State(Enum):
    IDLE = 1
    LISTENING = 2

state = State.IDLE

# --- Speech Recognizer Setup ---
recognizer = sr.Recognizer()
recognizer.pause_threshold = PAUSE_THRESHOLD
recognizer.energy_threshold = ENERGY_THRESHOLD

# --- Image Functions ---
def encode_image(image_path):
    """Encodes an image to base64."""
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")
    except Exception as e:
        logging.error(f"Encoding error: {e}")
        return None  

def analyze_image(image_path, question):
    """Analyzes an image using GPT-4o and returns the response."""
    base64_image = encode_image(image_path)
    if not base64_image:
        return "Image encoding failed."

    MODEL = "gpt-4o"

    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                        },
                    ],
                }
            ],
            max_tokens=10,  
        )
        return response.choices[0].message.content
    except Exception as e:
        logging.error(f"API call error: {e}")
        return f"Error during API call: {e}"

# --- Image Capture Function (Using OpenCV) ---
def capture_photo(output_file=IMAGE_FILE):
    """Captures an image using the PC webcam (OpenCV)."""
    try:
        cap = cv2.VideoCapture(0)  # Open the webcam (0 = default camera)
        if not cap.isOpened():
            logging.error("Error: Could not open the webcam.")
            return None

        ret, frame = cap.read()  # Capture a frame
        cap.release()  # Release the camera

        if ret:
            cv2.imwrite(output_file, frame)  # Save the captured image
            logging.info(f"Photo captured and saved as {output_file}")
            return output_file
        else:
            logging.error("Error: Failed to capture image.")
            return None

    except Exception as e:
        logging.error(f"Unexpected error capturing photo: {e}")
        return None

# --- Speech Recognition and Command Processing ---
def process_command(text):
    """Processes the recognized command and performs actions."""
    logging.info(f"Processing command: {text}")

    if "capture" in text:
        logging.info("Capturing image based on voice command...")
        image_path = capture_photo()
        if image_path:
            logging.info("Analyzing the captured image...")
            answer = analyze_image(image_path, "Describe the image")
            if answer:
                print("\nGPT-4o Response:\n", answer)
    elif any(keyword in text for keyword in COMMAND_KEYWORDS):
        logging.info(f"Analyzing image with question: {text}")
        answer = analyze_image(IMAGE_FILE, text)
        if answer:
            print("\nGPT-4o Response:\n", answer)
    else:
        logging.info("No specific command recognized.")

def listen_for_hotword():
    """Listens for the trigger phrase to activate the system."""
    global state
    try:
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=1)
            logging.info(f"Waiting for '{TRIGGER_PHRASE}' to start...")

            while state == State.IDLE:
                try:
                    audio = recognizer.listen(source, timeout=10, phrase_time_limit=5)
                    text = recognizer.recognize_google(audio).lower()
                    logging.info(f"You said: {text}")

                    if TRIGGER_PHRASE in text:
                        state = State.LISTENING
                        logging.info("Guide mode activated! Start speaking...")
                        return  

                except sr.UnknownValueError:
                    logging.warning("Could not understand audio.")
                except sr.WaitTimeoutError:
                    logging.debug(f"No response, still waiting for '{TRIGGER_PHRASE}'...")
                except sr.RequestError as e:
                    logging.error(f"API request error: {e}")

    except sr.RequestError as e:
        logging.error(f"Speech Recognition API Request Error: {e}")
    except Exception as e:
        logging.error(f"General error in hotword listening: {e}")

def listen_for_command(listening_duration=LISTENING_DURATION):
    """Listens for commands after activation, with a time limit."""
    global state
    start_time = time.time()

    try:
        with sr.Microphone() as source:
            logging.info("Listening for a command...")

            while state == State.LISTENING and time.time() - start_time < listening_duration:
                try:
                    audio = recognizer.listen(source, timeout=None, phrase_time_limit=5)
                    text = recognizer.recognize_google(audio).lower()
                    logging.info(f"You said: {text}")

                    if STOP_PHRASE in text:
                        state = State.IDLE
                        logging.info(f"Guide mode deactivated! Waiting for '{TRIGGER_PHRASE}' again.")
                        return  

                    process_command(text)

                except sr.UnknownValueError:
                    logging.warning("Could not understand audio.")
                except sr.WaitTimeoutError:
                    logging.debug("No response within phrase_time_limit.")
                except sr.RequestError as e:
                    logging.error(f"API request error: {e}")

    except sr.RequestError as e:
        logging.error(f"Speech Recognition API Request Error: {e}")
    except Exception as e:
        logging.error(f"General error in command listening: {e}")
    finally:
        if state == State.LISTENING:
            state = State.IDLE
            logging.info("Listening time expired. Returning to idle.")

# --- Main Loop ---
if __name__ == "__main__":
    try:
        while True:
            listen_for_hotword()
            listen_for_command()
    except KeyboardInterrupt:
        logging.info("Program terminated by user.")
    except Exception as e:
        logging.critical(f"Unhandled exception in main loop: {e}")
