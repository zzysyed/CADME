import pyttsx3
import threading

def speak(text, rate=165, volume=1.0):
    """Speak the given text asynchronously."""
    def _speak():
        engine = pyttsx3.init()
        engine.setProperty("rate", rate)
        engine.setProperty("volume", volume)
        voices = engine.getProperty("voices")
        for voice in voices:
            if "female" in voice.name.lower():
                engine.setProperty("voice", voice.id)
                break
        engine.say(text)
        engine.runAndWait()

    thread = threading.Thread(target=_speak)
    thread.start()
