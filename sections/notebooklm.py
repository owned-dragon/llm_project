"""
NotebookLM-style features for ResearchAI
Includes: Audio Overviews, Study Guides, Timeline Extraction, Briefing Documents
"""
import streamlit as st
import json
import re
from streamlit.components.v1 import html
from typing import Optional
from researchai.client import run_inference as client_run_inference
from researchai.ingestion import read_uploaded_files_with_markers as pkg_read_with_markers

# Optional Google Cloud Text-to-Speech (no hard dependency)
try:
    from google.cloud import texttospeech as gcloud_tts  # type: ignore
    GCLOUD_TTS_AVAILABLE = True
except Exception:
    gcloud_tts = None  # type: ignore
    GCLOUD_TTS_AVAILABLE = False


def generate_audio_overview(doc_text: str, model_name: str, style: str = "conversational") -> dict:
    """
    Generate a podcast-style audio overview script.
    Returns a dict with 'script', 'speakers', and 'segments'.
    """
    if not doc_text.strip():
        return {"script": "", "speakers": [], "segments": []}
    
    style_instructions = {
        "conversational": "Create an engaging, conversational dialogue between two hosts discussing the content like a podcast.",
        "educational": "Create an educational discussion with a teacher explaining concepts to a student.",
        "debate": "Create a debate-style discussion exploring different perspectives on the content."
    }
    
    instruction = f"""
{style_instructions.get(style, style_instructions["conversational"])}

Format the output as a JSON object with:
- "title": A catchy title for this overview
- "duration_estimate": Estimated duration in minutes
- "speakers": Array of speaker names/roles
- "segments": Array of dialogue segments, each with "speaker", "text", and "timestamp"

Make it engaging, accurate, and capture the key insights. Use natural language and conversational tone.
Keep the total script to 5-10 minutes of spoken content (roughly 750-1500 words).
"""
    
    try:
        response = client_run_inference(
            query="Generate an audio overview script for the uploaded documents.",
            mode="Research",
            url=None,
            doc_text=doc_text,
            model_name=model_name,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            max_output_tokens=4096,
            system_instruction=instruction,
        )
        
        # Try to parse JSON from response
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
        else:
            # Fallback: return raw text as script
            return {
                "title": "Document Overview",
                "duration_estimate": "5-10",
                "speakers": ["Host 1", "Host 2"],
                "segments": [{"speaker": "Host 1", "text": response, "timestamp": "00:00"}]
            }
    except Exception as e:
        return {"error": str(e), "script": "", "speakers": [], "segments": []}


def generate_study_guide(doc_text: str, model_name: str, difficulty: str = "intermediate") -> str:
    """
    Generate a comprehensive study guide from documents.
    """
    if not doc_text.strip():
        return ""
    
    difficulty_map = {
        "beginner": "high school or early undergraduate level",
        "intermediate": "undergraduate level",
        "advanced": "graduate or professional level"
    }
    
    instruction = f"""
Create a comprehensive study guide at {difficulty_map.get(difficulty, 'intermediate')} difficulty.

Include the following sections:
1. **Executive Summary** (2-3 paragraphs)
2. **Key Concepts** (5-10 main concepts with definitions)
3. **Important Facts & Figures** (bullet points)
4. **Core Arguments/Theories** (if applicable)
5. **Study Questions** (10-15 questions ranging from recall to analysis)
6. **Practice Problems** (if applicable to the content)
7. **Further Reading Suggestions** (related topics to explore)
8. **Glossary** (key terms and definitions)

Make it well-structured, comprehensive, and pedagogically sound.
"""
    
    try:
        return client_run_inference(
            query="Generate a study guide from the uploaded documents.",
            mode="Student",
            url=None,
            doc_text=doc_text,
            model_name=model_name,
            temperature=0.3,
            top_p=0.9,
            top_k=20,
            max_output_tokens=4096,
            system_instruction=instruction,
        )
    except Exception as e:
        return f"Error generating study guide: {e}"


def extract_timeline(doc_text: str, model_name: str) -> list:
    """
    Extract chronological events and create a timeline.
    Returns a list of timeline events.
    """
    if not doc_text.strip():
        return []
    
    instruction = """
Extract all chronological events, dates, and temporal information from the documents.

Format the output as a JSON array of events, each with:
- "date": The date/time (be as specific as possible)
- "event": Brief description of what happened
- "significance": Why this event matters
- "source": Which document/section this came from

Sort events chronologically. Include both explicit dates and relative temporal markers.
If no specific dates are found, create a logical sequence of events.
"""
    
    try:
        response = client_run_inference(
            query="Extract timeline and chronological events from the documents.",
            mode="Research",
            url=None,
            doc_text=doc_text,
            model_name=model_name,
            temperature=0.2,
            top_p=0.9,
            top_k=20,
            max_output_tokens=2048,
            system_instruction=instruction,
        )
        
        # Try to parse JSON from response
        json_match = re.search(r'\[.*\]', response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
        else:
            # Fallback: parse text for dates
            return [{"date": "Unknown", "event": response, "significance": "", "source": ""}]
    except Exception as e:
        return [{"error": str(e)}]


def generate_briefing_doc(doc_text: str, model_name: str, audience: str = "executive") -> str:
    """
    Generate a briefing document (executive summary style).
    """
    if not doc_text.strip():
        return ""
    
    audience_map = {
        "executive": "busy executives who need quick insights",
        "technical": "technical professionals who need detailed analysis",
        "general": "general audience with no specialized background"
    }
    
    instruction = f"""
Create a professional briefing document for {audience_map.get(audience, 'executives')}.

Structure:
1. **TL;DR** (2-3 sentences)
2. **Background** (1 paragraph)
3. **Key Findings** (5-7 bullet points)
4. **Critical Insights** (2-3 paragraphs)
5. **Implications** (what this means)
6. **Recommendations** (if applicable)
7. **Next Steps** (suggested actions or areas for further investigation)

Keep it concise, actionable, and focused on what matters most.
Use clear headings and bullet points for scannability.
"""
    
    try:
        return client_run_inference(
            query="Generate a briefing document from the uploaded materials.",
            mode="Research",
            url=None,
            doc_text=doc_text,
            model_name=model_name,
            temperature=0.3,
            top_p=0.9,
            top_k=20,
            max_output_tokens=2048,
            system_instruction=instruction,
        )
    except Exception as e:
        return f"Error generating briefing document: {e}"


def render_notebooklm_features(uploaded, mode: str, model_name: str, top_p: float, top_k: int, max_tokens: int):
    """
    Render the NotebookLM-style features section in Streamlit.
    """
    st.header("📚 NotebookLM Features")
    st.caption("AI-powered study tools inspired by Google NotebookLM")
    
    if not uploaded:
        st.info("📤 Upload documents in the sidebar to use NotebookLM features.")
        return
    
    # Cache document text
    if "cached_doc_text" not in st.session_state:
        st.session_state.cached_doc_text = ""
    
    doc_text = st.session_state.cached_doc_text or pkg_read_with_markers(uploaded)
    
    # Feature tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎙️ Audio Overview",
        "📖 Study Guide", 
        "📅 Timeline",
        "📋 Briefing Doc"
    ])
    
    # Tab 1: Audio Overview
    with tab1:
        st.subheader("Audio Overview Generator")
        st.write("Generate a podcast-style conversational overview of your documents.")
        
        col1, col2 = st.columns([2, 1])
        with col1:
            style = st.selectbox(
                "Conversation Style",
                ["conversational", "educational", "debate"],
                help="Choose the style of the audio overview"
            )
        with col2:
            if st.button("🎙️ Generate Audio Overview", type="primary", key="btn_audio_overview"):
                with st.spinner("Generating audio overview script..."):
                    result = generate_audio_overview(doc_text, model_name, style)
                    st.session_state.audio_overview = result
        
        if "audio_overview" in st.session_state and st.session_state.audio_overview:
            overview = st.session_state.audio_overview
            
            if "error" in overview:
                st.error(f"Error: {overview['error']}")
            else:
                st.success(f"✅ Generated: {overview.get('title', 'Audio Overview')}")
                st.caption(f"⏱️ Estimated duration: {overview.get('duration_estimate', 'N/A')} minutes")
                
                if overview.get("speakers"):
                    st.write(f"**Speakers:** {', '.join(overview['speakers'])}")
                
                st.markdown("---")
                st.markdown("### 🎬 Script")
                
                for segment in overview.get("segments", []):
                    speaker = segment.get("speaker", "Speaker")
                    text = segment.get("text", "")
                    timestamp = segment.get("timestamp", "")
                    
                    with st.container():
                        st.markdown(f"**{speaker}** `{timestamp}`")
                        st.write(text)
                        st.markdown("")
                
                # Download option
                script_text = "\n\n".join([
                    f"{seg.get('speaker', 'Speaker')} [{seg.get('timestamp', '')}]:\n{seg.get('text', '')}"
                    for seg in overview.get("segments", [])
                ])
                st.download_button(
                    "📥 Download Script",
                    script_text,
                    file_name="audio_overview_script.txt",
                    mime="text/plain"
                )

                # In-browser TTS (no extra deps) using Web Speech API
                try:
                    segments = overview.get("segments", [])
                    # Prepare a safe JSON payload for the front-end
                    payload = json.dumps([
                        {
                            "speaker": (s.get("speaker") or "Speaker"),
                            "text": (s.get("text") or "")
                        }
                        for s in segments if (s.get("text") or "").strip()
                    ])

                    st.markdown("---")
                    st.markdown("### 🔊 Play Podcast (Browser TTS)")

                    html_content = """
                        <div id=\"podcast-tts\" style=\"padding:8px;border:1px solid #eee;border-radius:8px;\">
                          <div style=\"display:flex;gap:8px;flex-wrap:wrap;align-items:center;\">
                            <button id=\"play\" style=\"padding:6px 10px;\">▶️ Play</button>
                            <button id=\"pause\" style=\"padding:6px 10px;\">⏸️ Pause</button>
                            <button id=\"resume\" style=\"padding:6px 10px;\">⏯️ Resume</button>
                            <button id=\"stop\" style=\"padding:6px 10px;\">⏹️ Stop</button>
                            <label style=\"margin-left:8px;\">Voice:
                              <select id=\"voice\"></select>
                            </label>
                            <label style=\"margin-left:8px;\">Rate <input id=\"rate\" type=\"range\" min=\"0.5\" max=\"1.5\" step=\"0.1\" value=\"1\"/></label>
                            <label style=\"margin-left:8px;\">Pitch <input id=\"pitch\" type=\"range\" min=\"0.5\" max=\"2\" step=\"0.1\" value=\"1\"/></label>
                            <label style=\"margin-left:8px;\">Volume <input id=\"volume\" type=\"range\" min=\"0\" max=\"1\" step=\"0.1\" value=\"1\"/></label>
                          </div>
                          <div id=\"status\" style=\"margin-top:8px;color:#666;\"></div>
                        </div>
                        <script>
                          const segments = __PAYLOAD__;
                          const synth = window.speechSynthesis;
                          let voices = [];
                          let queue = [];
                          let playing = false;
                          const status = document.getElementById('status');

                          function updateVoices() {
                            voices = synth.getVoices();
                            const sel = document.getElementById('voice');
                            sel.innerHTML = '';
                            voices.forEach((v, i) => {
                              const opt = document.createElement('option');
                              opt.value = i;
                              opt.textContent = (v.name || 'Voice') + ' (' + (v.lang || '') + ')';
                              sel.appendChild(opt);
                            });
                          }
                          updateVoices();
                          if (speechSynthesis.onvoiceschanged !== undefined) {
                            speechSynthesis.onvoiceschanged = updateVoices;
                          }

                          function buildQueue() {
                            const rate = parseFloat(document.getElementById('rate').value);
                            const pitch = parseFloat(document.getElementById('pitch').value);
                            const volume = parseFloat(document.getElementById('volume').value);
                            const vIdx = parseInt(document.getElementById('voice').value || '0');
                            const chosen = voices[vIdx] || null;
                            queue = segments.map((s) => {
                              const u = new SpeechSynthesisUtterance((s.speaker || 'Speaker') + ': ' + (s.text || ''));
                              if (chosen) u.voice = chosen;
                              u.rate = rate;
                              u.pitch = pitch;
                              u.volume = volume;
                              return u;
                            });
                          }

                          function speakQueue() {
                            if (!('speechSynthesis' in window)) {
                              status.textContent = 'Speech synthesis not supported in this browser.';
                              return;
                            }
                            synth.cancel();
                            buildQueue();
                            playing = true;
                            status.textContent = 'Playing...';
                            let i = 0;
                            function next() {
                              if (!playing || i >= queue.length) {
                                status.textContent = 'Stopped';
                                playing = false;
                                return;
                              }
                              const u = queue[i++];
                              u.onend = next;
                              synth.speak(u);
                            }
                            next();
                          }

                          document.getElementById('play').onclick = () => {
                            speakQueue();
                          };
                          document.getElementById('pause').onclick = () => {
                            if (synth.speaking && !synth.paused) synth.pause();
                            status.textContent = 'Paused';
                          };
                          document.getElementById('resume').onclick = () => {
                            if (synth.paused) synth.resume();
                            status.textContent = 'Playing...';
                          };
                          document.getElementById('stop').onclick = () => {
                            synth.cancel();
                            playing = false;
                            status.textContent = 'Stopped';
                          };
                        </script>
                    """

                    html(html_content.replace("__PAYLOAD__", payload), height=240, scrolling=False)
                except Exception:
                    pass

                # Optional: Google Cloud TTS export (downloadable MP3)
                st.markdown("---")
                st.markdown("### 🎼 Generate Audio File (Google Cloud TTS)")
                if not GCLOUD_TTS_AVAILABLE:
                    st.info(
                        "Google Cloud TTS not available. Install 'google-cloud-texttospeech' and set 'GOOGLE_APPLICATION_CREDENTIALS'."
                    )
                else:
                    colg1, colg2, colg3 = st.columns([2, 1, 1])
                    with colg1:
                        voice_name = st.text_input(
                            "Voice name",
                            value="en-US-Neural2-C",
                            help="Example voices: en-US-Neural2-C, en-GB-Neural2-D, en-US-Studio-M."
                        )
                    with colg2:
                        speaking_rate = st.slider("Rate", 0.25, 4.0, 1.0, 0.05)
                    with colg3:
                        pitch = st.slider("Pitch (st)", -20.0, 20.0, 0.0, 0.5)

                    if st.button("🎧 Generate MP3 with Google Cloud TTS", key="btn_gcloud_tts"):
                        segments = overview.get("segments", [])
                        # Build SSML to preserve speaker labels
                        ssml_parts = [
                            "<speak>"
                        ]
                        for s in segments:
                            text = (s.get("text") or "").strip()
                            spk = (s.get("speaker") or "Speaker").strip()
                            if not text:
                                continue
                            # Escape XML entities
                            esc_text = (
                                text.replace("&", "&amp;")
                                    .replace("<", "&lt;")
                                    .replace(">", "&gt;")
                            )
                            esc_spk = (
                                spk.replace("&", "&amp;")
                                   .replace("<", "&lt;")
                                   .replace(">", "&gt;")
                            )
                            ssml_parts.append(f"<p><s><emphasis level='moderate'>{esc_spk}:</emphasis> {esc_text}</s></p>")
                        ssml_parts.append("</speak>")
                        ssml = "".join(ssml_parts)

                        try:
                            client = gcloud_tts.TextToSpeechClient()  # type: ignore
                            synthesis_input = gcloud_tts.SynthesisInput(ssml=ssml)  # type: ignore

                            # Voice params: infer language from voice_name prefix if possible
                            lang_code = "en-US"
                            try:
                                # e.g., en-US-Neural2-C -> en-US
                                lang_code = "-".join(voice_name.split("-")[:2]) or "en-US"
                            except Exception:
                                pass

                            voice = gcloud_tts.VoiceSelectionParams(  # type: ignore
                                language_code=lang_code,
                                name=voice_name,
                            )
                            audio_config = gcloud_tts.AudioConfig(  # type: ignore
                                audio_encoding=gcloud_tts.AudioEncoding.MP3,  # type: ignore
                                speaking_rate=float(speaking_rate),
                                pitch=float(pitch),
                            )

                            with st.spinner("Synthesizing with Google Cloud TTS..."):
                                resp = client.synthesize_speech(
                                    input=synthesis_input,
                                    voice=voice,
                                    audio_config=audio_config,
                                )
                            audio_bytes = resp.audio_content  # type: ignore

                            if not audio_bytes:
                                st.error("No audio received from TTS service.")
                            else:
                                st.success("✅ MP3 generated")
                                st.audio(audio_bytes, format="audio/mp3")
                                st.download_button(
                                    "📥 Download MP3",
                                    data=audio_bytes,
                                    file_name="podcast_overview.mp3",
                                    mime="audio/mp3",
                                )
                        except Exception as e:
                            st.error(f"TTS failed: {e}")
    
    # Tab 2: Study Guide
    with tab2:
        st.subheader("Study Guide Generator")
        st.write("Create a comprehensive study guide with key concepts, questions, and practice materials.")
        
        col1, col2 = st.columns([2, 1])
        with col1:
            difficulty = st.selectbox(
                "Difficulty Level",
                ["beginner", "intermediate", "advanced"],
                index=1,
                help="Choose the target difficulty level"
            )
        with col2:
            if st.button("📖 Generate Study Guide", type="primary", key="btn_study_guide"):
                with st.spinner("Generating study guide..."):
                    guide = generate_study_guide(doc_text, model_name, difficulty)
                    st.session_state.study_guide = guide
        
        if "study_guide" in st.session_state and st.session_state.study_guide:
            st.markdown("---")
            st.markdown(st.session_state.study_guide)
            
            st.download_button(
                "📥 Download Study Guide",
                st.session_state.study_guide,
                file_name="study_guide.md",
                mime="text/markdown"
            )
    
    # Tab 3: Timeline
    with tab3:
        st.subheader("Timeline Extraction")
        st.write("Extract and visualize chronological events from your documents.")
        
        if st.button("📅 Extract Timeline", type="primary", key="btn_timeline"):
            with st.spinner("Extracting timeline..."):
                timeline = extract_timeline(doc_text, model_name)
                st.session_state.timeline = timeline
        
        if "timeline" in st.session_state and st.session_state.timeline:
            timeline = st.session_state.timeline
            
            if timeline and isinstance(timeline[0], dict) and "error" in timeline[0]:
                st.error(f"Error: {timeline[0]['error']}")
            else:
                st.success(f"✅ Extracted {len(timeline)} events")
                st.markdown("---")
                
                for i, event in enumerate(timeline, 1):
                    with st.expander(f"📌 {event.get('date', 'Unknown')} - {event.get('event', '')[:60]}..."):
                        st.markdown(f"**Date:** {event.get('date', 'Unknown')}")
                        st.markdown(f"**Event:** {event.get('event', '')}")
                        if event.get('significance'):
                            st.markdown(f"**Significance:** {event.get('significance', '')}")
                        if event.get('source'):
                            st.caption(f"Source: {event.get('source', '')}")
                
                # Download option
                timeline_text = "\n\n".join([
                    f"{i}. {e.get('date', 'Unknown')}\n   {e.get('event', '')}\n   Significance: {e.get('significance', '')}"
                    for i, e in enumerate(timeline, 1)
                ])
                st.download_button(
                    "📥 Download Timeline",
                    timeline_text,
                    file_name="timeline.txt",
                    mime="text/plain"
                )
    
    # Tab 4: Briefing Document
    with tab4:
        st.subheader("Briefing Document Generator")
        st.write("Generate an executive-style briefing document with key insights and recommendations.")
        
        col1, col2 = st.columns([2, 1])
        with col1:
            audience = st.selectbox(
                "Target Audience",
                ["executive", "technical", "general"],
                help="Choose the target audience for the briefing"
            )
        with col2:
            if st.button("📋 Generate Briefing", type="primary", key="btn_briefing"):
                with st.spinner("Generating briefing document..."):
                    briefing = generate_briefing_doc(doc_text, model_name, audience)
                    st.session_state.briefing_doc = briefing
        
        if "briefing_doc" in st.session_state and st.session_state.briefing_doc:
            st.markdown("---")
            st.markdown(st.session_state.briefing_doc)
            
            st.download_button(
                "📥 Download Briefing",
                st.session_state.briefing_doc,
                file_name="briefing_document.md",
                mime="text/markdown"
            )
