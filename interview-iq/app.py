import atexit
import logging
from pathlib import Path

import gradio as gr
from langsmith import traceable

from agents.coach_agent import CoachAgent
from agents.evaluator_agent import EvaluatorAgent
from agents.interviewer_agent import BANK, InterviewerAgent
from core.config import load_settings
from core.llm_client import LLMClient
from core.session_memory import SessionMemory
from core.voice import READ_QUESTION, STOP_PLAYBACK, VoiceError, transcribe_clip
from interview_bank import INTERVIEW_BANK
from resume.follow_up import maybe_insert_follow_up
from resume.interviewer import build_plan
from resume.parser import ResumeError
from services.interview_session import InterviewSession

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

settings = load_settings()

client = LLMClient(settings)
atexit.register(client.close)

evaluator = EvaluatorAgent(client)
coach = CoachAgent(client)
interviewer = InterviewerAgent(client)


class InterviewMemory(SessionMemory):
    def __init__(self):
        super().__init__()
        self.current_id = INTERVIEW_BANK[0]["id"]
        self.mode = None
        self.plan = []

    def clear(self):
        super().clear()
        self.current_id = INTERVIEW_BANK[0]["id"]
        self.mode = None
        self.plan = []


TOTAL_QUESTIONS = len(INTERVIEW_BANK)

CSS = (Path(__file__).resolve().parent / "ui" / "styles.css").read_text(
    encoding="utf-8"
)


def get_session(memory):
    return InterviewSession(
        evaluator=evaluator,
        coach=coach,
        memory=memory,
    )


def get_question(index, current_id=None, plan=None):
    total = len(plan) if plan else TOTAL_QUESTIONS
    if index >= total:
        return (
            "### Interview completed\n\n"
            "Generate your final report or ask your AI coach "
            "for personalized feedback."
        )

    question = (
        plan[index]
        if plan
        else BANK[current_id]
        if current_id
        else INTERVIEW_BANK[index]
    )
    source = f" · {question['source']}" if plan else ""
    if "parent_id" in question:
        source = f" · Follow-up to answer {index}"

    return (
        f"**Question {index + 1} of {total}** "
        f" · {question['topic']} "
        f" · {question['category'].title()}{source}\n\n"
        f"### {question['question']}"
    )


def build_progress(count, total=TOTAL_QUESTIONS):
    percentage = round(count / total * 100)

    return f"""
        <div class="progress-label">
            <span>Interview progress</span>
            <span>{percentage}%</span>
        </div>

        <div class="progress-track">
            <div class="progress-fill"
                 style="width: {percentage}%">
            </div>
        </div>
    """


def build_metrics(report, total=TOTAL_QUESTIONS):
    count = report["total_questions"]
    average = report["average_relevance"]
    fillers = report["total_fillers"]
    weakest = report["weakest_area"]

    weakest_topic = weakest["topic"] if count >= 2 and weakest else "—"

    return (
        f"### {count}/{total}\nQuestions answered",
        f"### {average:.1f}%\nAverage keyword relevance"
        if average is not None
        else "### —\nAverage keyword relevance",
        f"### {fillers}\nPotential fillers",
        f"### {weakest_topic}\nLowest keyword coverage",
        build_progress(count, total),
    )


def quality_label(item):
    quality = item["evaluation"].get("quality")
    return f"{quality['score']:g}/100" if quality else "Unavailable"


def build_scorecard(session):
    return [
        [
            item["question_id"],
            item["topic"],
            item["relevance_score"],
            quality_label(item),
            item["evaluation"]["detect_filler_words"]["total_fillers"],
        ]
        for item in session.memory.get_history()
    ]


def format_feedback(result, number):
    evaluation = result["evaluation"]

    relevance = evaluation["score_relevance"]
    fillers = evaluation["detect_filler_words"]
    star = evaluation.get("check_star_structure")

    matched = ", ".join(relevance["matched_keywords"]) or "None"

    missing = ", ".join(relevance["missing_keywords"]) or "None"

    feedback = (
        f"### Answer {number} · {result['topic']} · AI quality {quality_label(result)}\n\n"
        f"**Question answered:** {result['question']}\n\n"
        f"**Keyword coverage:** {result['relevance_score']}%\n\n"
        f"{result['feedback']}\n\n"
        "---\n\n"
        f"**Matched terms:** {matched}\n\n"
        f"**Unmatched terms:** {missing}\n\n"
        f"**Potential fillers:** {fillers['total_fillers']} "
        f"({fillers['filler_percentage']}%)"
    )

    if star:
        missing_star = ", ".join(star["missing"]) or "None"

        feedback += (
            f"\n\n**STAR score:** {star['score']}%"
            f"\n\n**Missing STAR components:** {missing_star}"
        )

    return feedback


def transcribe_answer(recording):
    try:
        return transcribe_clip(client, recording), None
    except VoiceError as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:
        logger.warning("Transcription failed: %s", type(exc).__name__)
        raise gr.Error("Could not transcribe. Retry or type your answer.") from exc


def start_resume(path, memory):
    if memory.count() or memory.plan:
        raise gr.Error("Restart the interview before loading another resume.")
    if not path:
        raise gr.Error("Select a PDF first.")
    try:
        plan = build_plan(path)
    except ResumeError as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:
        logger.error("Resume indexing failed: %s", type(exc).__name__)
        raise gr.Error(
            "Cannot index PDF. Check model download access and retry."
        ) from exc
    fresh = InterviewMemory()
    fresh.plan = plan
    fresh.current_id = plan[0]["id"]
    fresh.mode = "Resume"
    return (
        fresh,
        get_question(0, plan=plan),
        "",
        gr.update(visible=False),
        None,
        gr.update(visible=False),
        None,
        "",
        gr.update(visible=True),
    )


@traceable(
    name="Interview IQ - Answer Submission",
    run_type="chain",
    process_inputs=lambda inputs: {
        "mode": inputs.get("mode"),
    },
    process_outputs=lambda outputs: {
        "status": "completed",
    },
)
def submit_answer(answer, memory, mode):
    if not answer or not answer.strip():
        raise gr.Error("Please enter an answer.")

    if len(answer) > 4000:
        raise gr.Error("Please keep your answer under 4,000 characters.")

    index = memory.count()

    if index >= (len(memory.plan) or TOTAL_QUESTIONS):
        raise gr.Error("The interview is already complete.")

    session = get_session(memory)

    try:
        result = session.submit_answer(
            memory.plan[index] if memory.plan else BANK[memory.current_id],
            answer.strip(),
        )

        report = session.generate_final_report()
        memory.mode = memory.mode or mode
        if memory.plan:
            maybe_insert_follow_up(memory.plan, index, result, client)
        total = len(memory.plan) or TOTAL_QUESTIONS
        completed = memory.count() >= total
        if not completed and memory.plan:
            memory.current_id = memory.plan[memory.count()]["id"]
        elif not completed:
            next_question = (
                interviewer.select(memory.get_history())
                if memory.mode == "Adaptive"
                else INTERVIEW_BANK[memory.count()]
            )
            memory.current_id = next_question["id"]

        return (
            memory,
            get_question(memory.count(), memory.current_id, memory.plan),
            gr.update(value="", interactive=not completed),
            format_feedback(result, memory.count()),
            build_scorecard(session),
            *build_metrics(report, total),
            gr.update(interactive=not completed),
            gr.update(visible=False)
            if memory.plan
            else gr.update(value=memory.mode, interactive=False),
            gr.update(visible=False),
            None,
            None,
            "",
            gr.update(visible=not completed),
            "",
            "",
        )

    except Exception as exc:
        logger.error("Evaluation failed: %s", type(exc).__name__)
        raise gr.Error(
            "Evaluation failed. Check your connection or API limits."
        ) from exc


def ask_coach(question, memory):
    if not question or not question.strip():
        raise gr.Error("Enter a question for your coach.")

    if memory.count() == 0:
        raise gr.Error("Complete at least one question first.")

    if len(question) > 1000:
        raise gr.Error("Please keep your question under 1,000 characters.")

    session = get_session(memory)

    try:
        response = session.ask_agent(question.strip())
        return response

    except Exception as exc:
        logger.error("Coach failed: %s", type(exc).__name__)
        raise gr.Error("Unable to contact the AI coach.") from exc


def generate_report(memory):
    if memory.count() == 0:
        raise gr.Error("Complete at least one question first.")

    session = get_session(memory)
    report = session.generate_final_report()

    weakest = report["weakest_area"]
    strongest = report["strongest_area"]

    missing = ", ".join(weakest["missing_keywords"]) or "None"

    rows = memory.get_history()
    scores = [
        r["evaluation"]["quality"]["score"]
        for r in rows
        if r["evaluation"].get("quality")
    ]
    average = f"{sum(scores) / len(scores):.1f}/100" if scores else "Unavailable"
    history = "\n".join(
        f"- **{r['question_id']} · {r['topic']}** — AI quality {quality_label(r)}, "
        f"keywords {r['relevance_score']}%"
        for r in rows
    )

    return (
        "## Interview Performance Report\n\n"
        f"**Questions completed:** "
        f"{report['total_questions']}/{len(memory.plan) or TOTAL_QUESTIONS}\n\n"
        f"**Average keyword relevance:** {report['average_relevance']}%\n\n"
        f"**Average AI quality:** {average} ({len(scores)}/{len(rows)} scored)\n\n"
        f"**Total potential fillers:** {report['total_fillers']}\n\n"
        "---\n\n"
        "### Highest keyword coverage\n\n"
        f"{strongest['topic']} — {strongest['score']}%\n\n"
        "### Lowest keyword coverage\n\n"
        f"{weakest['topic']} — {weakest['score']}%\n\n"
        f"**Question:** {weakest['question']}\n\n"
        f"**Concepts to review:** {missing}\n\n"
        "### Performance breakdown\n\n"
        f"{history}\n\n"
        "---\n\n"
        "*Relevance measures expected keyword coverage. "
        "It does not independently verify technical correctness.*"
    )


def reset_interview():
    memory = InterviewMemory()

    session = get_session(memory)
    report = session.generate_final_report()

    return (
        memory,
        get_question(0),
        gr.update(value="", interactive=True),
        "Submit an answer to receive feedback.",
        [],
        *build_metrics(report),
        gr.update(interactive=True),
        gr.update(interactive=True, visible=True, value="Fixed"),
        gr.update(visible=True),
        None,
        None,
        "",
        gr.update(visible=True),
        "",
        "",
        "",
    )


with gr.Blocks(title="InterviewIQ", delete_cache=(600, 1800)) as demo:
    memory_state = gr.State(value=InterviewMemory)

    gr.Markdown(
        "# InterviewIQ\nPractice technical interviews with personalized AI coaching.",
        elem_id="hero",
    )

    mode = gr.Radio(
        choices=["Fixed", "Adaptive"],
        value="Fixed",
        label="Interview mode",
        info="Fixed covers all topics. Adaptive uses some of the four slots for follow-ups. Restart to switch.",
    )

    with gr.Accordion("Practice with a resume", open=False) as resume_panel:
        gr.Markdown(
            "Choose a text PDF (10 MiB, 30 pages max). Expect four main questions and up to two follow-ups "
            "based on your answers. The first run downloads an embedding model. "
            "Questions and answers go to Groq. Avoid confidential details."
        )
        resume_file = gr.File(label="Resume PDF", file_types=[".pdf"], type="filepath")
        resume_button = gr.Button("Start resume interview")

    progress = gr.HTML(build_progress(0))

    with gr.Row():
        questions_metric = gr.Markdown(
            f"### 0/{TOTAL_QUESTIONS}\nQuestions answered",
            elem_classes=["metric"],
        )

        average_metric = gr.Markdown(
            "### —\nAverage keyword relevance",
            elem_classes=["metric"],
        )

        filler_metric = gr.Markdown(
            "### 0\nPotential fillers",
            elem_classes=["metric"],
        )

        weakest_metric = gr.Markdown(
            "### —\nLowest keyword coverage",
            elem_classes=["metric"],
        )

    with gr.Row(equal_height=True):
        with gr.Column(scale=1, elem_classes=["panel"]):
            gr.Markdown("## Interview")

            current_question = gr.Markdown(
                get_question(0),
                elem_id="question",
            )

            with gr.Column() as voice_panel:
                with gr.Row():
                    read_button = gr.Button("Read question aloud")
                    stop_button = gr.Button("Stop playback")
                playback_status = gr.Markdown()
                with gr.Accordion("Answer by voice", open=False):
                    gr.Markdown(
                        "Record up to 90 seconds. Transcribe sends audio to Groq. "
                        "Review the text before adding it to your answer."
                    )
                    recording = gr.Audio(
                        sources=["microphone"],
                        type="numpy",
                        label="Recording",
                    )
                    transcribe_button = gr.Button("Transcribe with Whisper")
                    transcript = gr.Textbox(label="Editable transcript", lines=3)
                    append_button = gr.Button("Add transcript to answer")

            answer_box = gr.Textbox(
                label="Your answer",
                placeholder="Explain your approach, reasoning and outcome...",
                lines=8,
                max_lines=15,
                elem_id="answer",
            )

            submit_button = gr.Button(
                "Submit Answer →",
                variant="primary",
                elem_id="submit",
            )

        with gr.Column(scale=1, elem_classes=["panel"]):
            gr.Markdown("## Previous answer feedback")

            feedback_panel = gr.Markdown(
                "Submit your first answer to receive feedback.",
                elem_id="feedback",
            )

    with gr.Column(elem_classes=["panel"]):
        gr.Markdown("## Performance Scorecard")

        scorecard = gr.Dataframe(
            headers=[
                "Question",
                "Topic",
                "Keywords (%)",
                "AI quality",
                "Fillers",
            ],
            datatype=["str", "str", "number", "str", "number"],
            value=[],
            interactive=False,
        )

    with gr.Column(elem_classes=["panel"]):
        gr.Markdown("## AI Interview Coach")

        with gr.Row():
            weakness_button = gr.Button("My weakest area")

            improve_button = gr.Button("How can I improve?")

            example_button = gr.Button("Show a better answer")

        coach_question = gr.Textbox(
            label="Ask your coach",
            placeholder="Ask anything about your interview performance...",
            lines=2,
        )

        coach_button = gr.Button(
            "Ask Coach",
            variant="primary",
        )

        coach_response = gr.Markdown(elem_id="coach-response")

    with gr.Row():
        report_button = gr.Button(
            "Generate Performance Report",
            variant="primary",
            elem_id="report-button",
        )

        reset_button = gr.Button(
            "Restart Interview",
            variant="secondary",
        )

    final_report = gr.Markdown()

    dashboard_outputs = [
        memory_state,
        current_question,
        answer_box,
        feedback_panel,
        scorecard,
        questions_metric,
        average_metric,
        filler_metric,
        weakest_metric,
        progress,
        submit_button,
        mode,
        resume_panel,
        resume_file,
        recording,
        transcript,
        voice_panel,
    ]

    read_button.click(
        fn=None, inputs=current_question, outputs=playback_status, js=READ_QUESTION
    )
    stop_button.click(fn=None, js=STOP_PLAYBACK)
    recording.start_recording(fn=None, js=STOP_PLAYBACK)
    transcribe_button.click(
        fn=transcribe_answer,
        inputs=recording,
        outputs=[transcript, recording],
        concurrency_id="interview-write",
        concurrency_limit=1,
    )
    append_button.click(
        fn=None,
        inputs=[answer_box, transcript],
        outputs=[answer_box, transcript],
        js="""(draft, clip) => {
            const text = (clip || "").trim();
            if (!text) return [draft || "", ""];
            return [[draft || "", text].filter(Boolean).join(" "), ""];
        }""",
    )
    for button in (submit_button, reset_button, resume_button):
        button.click(fn=None, js=STOP_PLAYBACK)

    resume_button.click(
        fn=start_resume,
        inputs=[resume_file, memory_state],
        outputs=[
            memory_state,
            current_question,
            answer_box,
            mode,
            resume_file,
            resume_panel,
            recording,
            transcript,
            voice_panel,
        ],
        concurrency_id="interview-write",
        concurrency_limit=1,
    )

    submit_button.click(
        fn=submit_answer,
        concurrency_id="interview-write",
        concurrency_limit=1,
        inputs=[answer_box, memory_state, mode],
        outputs=[
            *dashboard_outputs,
            coach_response,
            final_report,
        ],
    )

    coach_button.click(
        fn=ask_coach,
        inputs=[coach_question, memory_state],
        outputs=coach_response,
    )

    coach_question.submit(
        fn=ask_coach,
        inputs=[coach_question, memory_state],
        outputs=coach_response,
    )

    weakness_button.click(
        fn=lambda memory: ask_coach(
            "What is my weakest area and why?",
            memory,
        ),
        inputs=memory_state,
        outputs=coach_response,
    )

    improve_button.click(
        fn=lambda memory: ask_coach(
            "Give me three specific improvements based on my answers.",
            memory,
        ),
        inputs=memory_state,
        outputs=coach_response,
    )

    example_button.click(
        fn=lambda memory: ask_coach(
            "Rewrite my most recent answer as a strong interview "
            "response without inventing personal achievements.",
            memory,
        ),
        inputs=memory_state,
        outputs=coach_response,
    )

    report_button.click(
        fn=generate_report,
        inputs=memory_state,
        outputs=final_report,
    )

    reset_button.click(
        fn=reset_interview,
        concurrency_id="interview-write",
        concurrency_limit=1,
        inputs=[],
        outputs=[
            *dashboard_outputs,
            coach_question,
            coach_response,
            final_report,
        ],
    )


if __name__ == "__main__":
    demo.queue().launch(
        inbrowser=True,
        max_file_size=10 * 1024 * 1024,
        css=CSS,
        theme=gr.themes.Soft(
            primary_hue="teal",
            secondary_hue="blue",
            neutral_hue="slate",
        ),
    )
