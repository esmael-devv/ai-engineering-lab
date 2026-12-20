import atexit
import logging
from pathlib import Path

import gradio as gr

from agents.coach_agent import CoachAgent
from agents.evaluator_agent import EvaluatorAgent
from agents.interviewer_agent import BANK, InterviewerAgent
from core.config import load_settings
from core.llm_client import LLMClient
from core.session_memory import SessionMemory
from interview_bank import INTERVIEW_BANK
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

    def clear(self):
        super().clear()
        self.current_id = INTERVIEW_BANK[0]["id"]
        self.mode = None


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


def get_question(index, current_id=None):
    if index >= TOTAL_QUESTIONS:
        return (
            "### Interview completed\n\n"
            "Generate your final report or ask your AI coach "
            "for personalized feedback."
        )

    question = BANK[current_id] if current_id else INTERVIEW_BANK[index]

    return (
        f"**Question {index + 1} of {TOTAL_QUESTIONS}** "
        f" · {question['topic']} "
        f" · {question['category'].title()}\n\n"
        f"### {question['question']}"
    )


def build_progress(count):
    percentage = round(count / TOTAL_QUESTIONS * 100)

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


def build_metrics(report):
    count = report["total_questions"]
    average = report["average_relevance"]
    fillers = report["total_fillers"]
    weakest = report["weakest_area"]

    weakest_topic = weakest["topic"] if count >= 2 and weakest else "—"

    return (
        f"### {count}/{TOTAL_QUESTIONS}\nQuestions answered",
        f"### {average:.1f}%\nAverage keyword relevance"
        if average is not None
        else "### —\nAverage keyword relevance",
        f"### {fillers}\nPotential fillers",
        f"### {weakest_topic}\nLowest keyword coverage",
        build_progress(count),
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


def format_feedback(result):
    evaluation = result["evaluation"]

    relevance = evaluation["score_relevance"]
    fillers = evaluation["detect_filler_words"]
    star = evaluation.get("check_star_structure")

    matched = ", ".join(relevance["matched_keywords"]) or "None"

    missing = ", ".join(relevance["missing_keywords"]) or "None"

    feedback = (
        f"### {result['topic']} · AI quality {quality_label(result)}\n\n"
        f"**Keyword relevance:** {result['relevance_score']}%\n\n"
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


def submit_answer(answer, memory, mode):
    if not answer or not answer.strip():
        raise gr.Error("Please enter an answer.")

    if len(answer) > 4000:
        raise gr.Error("Please keep your answer under 4,000 characters.")

    index = memory.count()

    if index >= TOTAL_QUESTIONS:
        raise gr.Error("The interview is already complete.")

    session = get_session(memory)

    try:
        result = session.submit_answer(
            BANK[memory.current_id],
            answer.strip(),
        )

        report = session.generate_final_report()
        memory.mode = memory.mode or mode
        completed = memory.count() >= TOTAL_QUESTIONS
        if not completed:
            next_question = (
                interviewer.select(memory.get_history())
                if memory.mode == "Adaptive"
                else INTERVIEW_BANK[memory.count()]
            )
            memory.current_id = next_question["id"]

        return (
            memory,
            get_question(memory.count(), memory.current_id),
            gr.update(value="", interactive=not completed),
            format_feedback(result),
            build_scorecard(session),
            *build_metrics(report),
            gr.update(interactive=not completed),
            gr.update(value=memory.mode, interactive=False),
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
    scores = [r["evaluation"]["quality"]["score"] for r in rows if r["evaluation"].get("quality")]
    average = f"{sum(scores) / len(scores):.1f}/100" if scores else "Unavailable"
    history = "\n".join(
        f"- **{r['question_id']} · {r['topic']}** — AI quality {quality_label(r)}, "
        f"keywords {r['relevance_score']}%"
        for r in rows
    )

    return (
        "## Interview Performance Report\n\n"
        f"**Questions completed:** "
        f"{report['total_questions']}/{TOTAL_QUESTIONS}\n\n"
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
        gr.update(interactive=True),
        "",
        "",
        "",
    )


with gr.Blocks(title="InterviewIQ") as demo:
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
            gr.Markdown("## AI Feedback")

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
    ]

    submit_button.click(
        fn=submit_answer,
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
        css=CSS,
        theme=gr.themes.Soft(
            primary_hue="teal",
            secondary_hue="blue",
            neutral_hue="slate",
        ),
    )
