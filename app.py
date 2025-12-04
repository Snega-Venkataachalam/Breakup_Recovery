from agno.agent import Agent
from agno.models.google import Gemini
from agno.media import Image as AgnoImage
from agno.tools.duckduckgo import DuckDuckGoTools
import streamlit as st
from typing import List
import logging
from pathlib import Path
import tempfile
import time
import os
from PIL import Image

# -----------------------------------------------------------
# LOGGING
# -----------------------------------------------------------
logging.basicConfig(level=logging.ERROR)
logger = logging.getLogger(__name__)

# -----------------------------------------------------------
# GLOBAL RATE LIMIT SETTINGS
# -----------------------------------------------------------
MIN_CALL_DELAY = 1.2   # Gemini free-tier allows 1 request / second


# -----------------------------------------------------------
# SAFE API WRAPPER
# -----------------------------------------------------------
def safe_run(agent, prompt, images=None, retries=5, delay=6):
    """
    Ensures stable LLM execution with automatic rate-limit handling.
    """
    for attempt in range(retries):
        try:
            return agent.run(prompt, images=images)
        except Exception as e:
            if "429" in str(e) or "Too Many Requests" in str(e):
                logger.warning(f"⚠️ Rate limit hit. Retrying in {delay}s...")
                time.sleep(delay)
            else:
                logger.error(f"Agent error: {str(e)}")
                raise e

    raise Exception("API request failed after multiple retries due to rate limiting.")


# -----------------------------------------------------------
# IMAGE PREPROCESSING (reduces API load)
# -----------------------------------------------------------
def compress_and_save_image(uploaded_file):
    """
    Saves uploaded images as compressed .jpg to avoid Gemini overload.
    """
    try:
        img = Image.open(uploaded_file)
        img = img.convert("RGB")
        img.thumbnail((1024, 1024))  # Resize

        temp_path = os.path.join(tempfile.gettempdir(), f"compressed_{uploaded_file.name}.jpg")
        img.save(temp_path, "JPEG", quality=80)

        return AgnoImage(filepath=Path(temp_path))

    except Exception as e:
        logger.error(f"Image processing error: {str(e)}")
        return None


# -----------------------------------------------------------
# INITIALIZE 4 AI AGENTS
# -----------------------------------------------------------
def initialize_agents(api_key: str):
    try:
        model = Gemini(
            id="gemini-2.0-flash",
            api_key=api_key
        )

        therapist_agent = Agent(
            model=model,
            name="Therapist Agent",
            instructions=[
                "You are an empathetic therapist.",
                "Provide emotional validation and gentle comfort.",
                "Analyze both text and images.",
            ],
            markdown=True
        )

        closure_agent = Agent(
            model=model,
            name="Closure Agent",
            instructions=[
                "You specialize in emotional closure.",
                "Write unsent messages and help release emotions.",
            ],
            markdown=True
        )

        routine_agent = Agent(
            model=model,
            name="Recovery Routine Agent",
            instructions=[
                "Design a 7-day breakup recovery routine.",
                "Suggest fun tasks, self-care, detox, playlists.",
            ],
            markdown=True
        )

        honesty_agent = Agent(
            model=model,
            name="Brutal Honesty Agent",
            tools=[DuckDuckGoTools()],
            instructions=[
                "Provide direct, raw, unapologetic feedback.",
                "Help user understand what went wrong.",
            ],
            markdown=True
        )

        return therapist_agent, closure_agent, routine_agent, honesty_agent

    except Exception as e:
        st.error("❌ Failed to initialize agents.")
        logger.error(str(e))
        return None, None, None, None


# -----------------------------------------------------------
# STREAMLIT UI
# -----------------------------------------------------------
st.set_page_config(page_title="💔 Breakup Recovery Squad", page_icon="💔", layout="wide")

# SIDEBAR
with st.sidebar:
    st.header("🔑 API Configuration")

    api_key = st.text_input(
        "Enter your Gemini API Key",
        type="password",
        placeholder="Paste your key here"
    )

    if api_key:
        st.success("API Key detected ✔")
    else:
        st.warning("Enter API key to start.")


# MAIN UI
st.title("💔 Breakup Recovery Squad")
st.markdown("Share your feelings or upload chat screenshots. We’ll guide you through your healing journey.")

col1, col2 = st.columns(2)

with col1:
    st.subheader("💬 Your Feelings")
    user_input = st.text_area("What happened? How do you feel?", height=150)

with col2:
    st.subheader("🖼 Upload Screenshots (optional)")
    uploaded_files = st.file_uploader("Upload JPG/PNG files", accept_multiple_files=True, type=["jpg", "jpeg", "png"])

    if uploaded_files:
        for u in uploaded_files:
            st.image(u, caption=u.name, use_container_width=True)


# -----------------------------------------------------------
# PROCESS ACTION
# -----------------------------------------------------------
if st.button("💝 Get Recovery Plan"):

    if not api_key:
        st.warning("Please enter API key first.")
        st.stop()

    therapist, closure, routine, honesty = initialize_agents(api_key)

    if not all([therapist, closure, routine, honesty]):
        st.error("Agent initialization failed.")
        st.stop()

    if not (user_input or uploaded_files):
        st.warning("Please enter feelings or upload screenshots.")
        st.stop()

    # Process images
    all_images = []
    if uploaded_files:
        for f in uploaded_files:
            img = compress_and_save_image(f)
            if img:
                all_images.append(img)

    st.header("💗 Your Personalized Recovery Plan")

    # ----------------------------------------------------
    # 1. THERAPIST AGENT
    # ----------------------------------------------------
    with st.spinner("🤗 Providing emotional support…"):
        prompt = f"""
        The user is going through a breakup.
        Their message: {user_input}

        Provide:
        - Emotional validation
        - Gentle comfort
        - Relatable human feeling
        """
        res = safe_run(therapist, prompt, images=all_images)
        st.subheader("🤗 Emotional Support")
        st.markdown(res.content)
        time.sleep(MIN_CALL_DELAY)

    # ----------------------------------------------------
    # 2. CLOSURE AGENT
    # ----------------------------------------------------
    with st.spinner("✍️ Writing closure messages…"):
        prompt = f"""
        The user needs emotional closure.
        Their situation: {user_input}

        Provide:
        - Unsent message template
        - Emotional release ritual
        """
        res = safe_run(closure, prompt, images=all_images)
        st.subheader("✍️ Closure & Letting Go")
        st.markdown(res.content)
        time.sleep(MIN_CALL_DELAY)

    # ----------------------------------------------------
    # 3. ROUTINE AGENT
    # ----------------------------------------------------
    with st.spinner("📅 Creating your 7-day recovery plan…"):
        prompt = f"""
        The user is healing from a breakup.

        Create:
        - A structured 7-day recovery schedule
        - Self-care tasks
        - Mood-boosting activities
        """
        res = safe_run(routine, prompt, images=all_images)
        st.subheader("📅 7-Day Recovery Plan")
        st.markdown(res.content)
        time.sleep(MIN_CALL_DELAY)

    # ----------------------------------------------------
    # 4. BRUTAL HONESTY AGENT
    # ----------------------------------------------------
    with st.spinner("💪 Giving honest perspective…"):
        prompt = f"""
        Analyze breakup situation bluntly.
        User message: {user_input}

        Provide:
        - Truthful feedback
        - What went wrong
        - Hard but motivating truths
        """
        res = safe_run(honesty, prompt, images=all_images)
        st.subheader("💪 Honest Perspective")
        st.markdown(res.content)

# FOOTER
st.markdown("""
---
<center>Made with ❤️ by the Breakup Recovery Squad</center>
""", unsafe_allow_html=True)
