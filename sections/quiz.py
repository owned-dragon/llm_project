import json
from typing import Optional

import streamlit as st
from researchai.client import configure as configure_api, run_inference
from researchai.ingestion import read_uploaded_files_with_markers as pkg_read_with_markers

try:
    from gtts import gTTS
except Exception:
    gTTS = None
from io import BytesIO


def _parse_quiz_json(quiz_text: str):
    try:
        return json.loads(quiz_text)
    except Exception:
        try:
            start = quiz_text.find('[')
            end = quiz_text.rfind(']')
            if start != -1 and end != -1 and end > start:
                return json.loads(quiz_text[start:end+1])
        except Exception:
            return []
    return []


def render_quiz(uploaded, url: Optional[str], mode: str, model_name: str, top_p: float, top_k: int, max_tokens: int):
    st.markdown("## Quiz from PDF(s)")
    st.caption("Generates questions and answers based solely on the uploaded PDF/TXT documents")

    quiz_n = st.number_input("Number of questions (1-20)", min_value=1, max_value=20, value=5, step=1)
    gen_label = "Generating..." if st.session_state.get("quiz_loading", False) else "Generate Quiz"
    gen_quiz = st.button(gen_label, disabled=st.session_state.get("quiz_loading", False), key="gen_quiz_btn")

    if gen_quiz:
        st.session_state.quiz_loading = True
        progress = st.progress(0)
        try:
            configure_api(None)
            if not (uploaded and len(uploaded) > 0):
                st.warning("Please upload at least one PDF/TXT to generate a quiz.")
            else:
                progress.progress(10)
                auto_instruction_quiz = (
                    "Create a quiz based ONLY on the provided uploaded documents. "
                    "Return STRICT JSON only: a list of objects with fields 'question' and 'answer'. "
                    "Avoid any markdown, commentary, or code fences."
                )
                quiz_doc_text = pkg_read_with_markers(uploaded)
                prompt_topic = f"Generate {int(quiz_n)} high-quality Q&A pairs strictly based on the uploaded documents."
                with st.spinner("Generating quiz..."):
                    progress.progress(30)
                    quiz_text = run_inference(
                        query=prompt_topic,
                        mode=mode,
                        url=None,
                        doc_text=quiz_doc_text or None,
                        model_name=model_name,
                        temperature=0.2,
                        top_p=top_p,
                        top_k=top_k,
                        max_output_tokens=min(max_tokens, 2048),
                        system_instruction=auto_instruction_quiz,
                    )
                progress.progress(70)
                parsed = _parse_quiz_json(quiz_text)
                if isinstance(parsed, dict):
                    parsed = [parsed]
                normalized = []
                if isinstance(parsed, list):
                    for item in parsed:
                        if isinstance(item, dict):
                            q = str(item.get('question', '')).strip()
                            a = str(item.get('answer', '')).strip()
                            if q and a:
                                normalized.append({'question': q, 'answer': a})
                st.session_state.quiz = normalized
                progress.progress(95)
                if not st.session_state.quiz:
                    st.info("Could not parse quiz JSON. Please try again.")
        except Exception as e:
            st.error(f"Quiz generation failed: {e}")
        finally:
            progress.progress(100)
            st.session_state.quiz_loading = False

    if st.session_state.get("quiz"):
        st.markdown("### Generated Quiz")
        for idx, qa in enumerate(st.session_state.quiz, start=1):
            with st.expander(f"Q{idx}. {qa['question']}"):
                st.markdown(qa['answer'])

    # Voice Quiz Assistant
    if st.session_state.get("quiz"):
        st.markdown("---")
        st.subheader("Voice Quiz Assistant")
        # Track current index and user input
        if "vq_idx" not in st.session_state:
            st.session_state.vq_idx = 0
        total = len(st.session_state.quiz)
        if total == 0:
            return
        st.caption(f"Question {st.session_state.vq_idx + 1} of {total}")
        current = st.session_state.quiz[st.session_state.vq_idx]
        st.markdown(f"**Question:** {current['question']}")
        cols_v = st.columns([1, 1, 2])
        with cols_v[0]:
            speak_q = st.button("🔊 Speak Question", key="vq_speak")
        with cols_v[1]:
            next_q = st.button("Next ➡", key="vq_next")
        user_ans = st.text_area("Your answer", key="vq_user_ans", height=120)
        eval_btn = st.button("Evaluate", key="vq_eval")

        if speak_q and gTTS is not None:
            try:
                text_q = current['question'][:800]
                key = hash((st.session_state.vq_idx, text_q))
                if st.session_state.get("vq_tts_key") == key and st.session_state.get("vq_tts_bytes"):
                    st.audio(st.session_state.vq_tts_bytes, format="audio/mp3")
                else:
                    with st.spinner("Creating audio for question..."):
                        tts = gTTS(text=text_q, lang="en")
                        buf = BytesIO(); tts.write_to_fp(buf); buf.seek(0)
                        audio_bytes = buf.read()
                        st.session_state.vq_tts_key = key
                        st.session_state.vq_tts_bytes = audio_bytes
                        st.audio(audio_bytes, format="audio/mp3")
            except Exception as e:
                st.info(f"Audio unavailable: {e}")

        if eval_btn:
            try:
                configure_api(None)
                with st.spinner("Evaluating your answer..."):
                    feedback = run_inference(
                        query=(
                            f"Question: {current['question']}\n"
                            f"Reference answer: {current['answer']}\n"
                            f"Student answer: {user_ans}"
                        ),
                        mode=mode,
                        url=None,
                        doc_text=None,
                        model_name=model_name,
                        temperature=0.2,
                        top_p=top_p,
                        top_k=top_k,
                        max_output_tokens=min(max_tokens, 600),
                        system_instruction=(
                            "Evaluate briefly in 3 bullets: correctness, key missing point, and one hint to improve."
                        ),
                    )
                st.markdown("### Feedback")
                st.markdown(feedback)
            except Exception as e:
                st.error(f"Evaluation failed: {e}")

        if next_q:
            st.session_state.vq_idx = (st.session_state.vq_idx + 1) % total
