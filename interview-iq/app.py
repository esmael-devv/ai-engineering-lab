import atexit
import logging

import gradio as gr

from agents.coach_agent import CoachAgent
from agents.evaluator_agent import EvaluatorAgent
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

TOTAL_QUESTIONS = len(INTERVIEW_BANK)


def get_session(memory):
    return InterviewSession(
        evaluator=evaluator,
        coach=coach,
        memory=memory,
    )


def get_question(index):
    if index >= TOTAL_QUESTIONS:
        return (
            "### Interview completed\n\n"
            "Generate your final report or ask your AI coach "
            "for personalized feedback."
        )

    question = INTERVIEW_BANK[index]

    return (
        f"**Question {index + 1} of {TOTAL_QUESTIONS}** "
        f" · {question['topic']} "
        f" · {question['category'].title()}\n\n"
        f"### {question['question']}"
    )


def build_metrics(report):
    count = report["total_questions"]
    average = report["average_relevance"]
    fillers = report["total_fillers"]
    weakest = report["weakest_area"]

    return (
        f"### {count}/{TOTAL_QUESTIONS}\nQuestions answered",
        f"### {average:.2f}%\nAverage relevance"
        if average is not None
        else "### —\nAverage relevance",
        f"### {fillers}\nPotential fillers",
        f"### {weakest['topic']}\nWeakest area" if weakest else "### —\nWeakest area",
    )


def build_scorecard(session):
    return [
        [
            item["question_id"],
            item["topic"],
            item["relevance"],
            item["fillers"],
        ]
        for item in session.get_scorecard()
    ]


def format_feedback(result):
    evaluation = result["evaluation"]

    relevance = evaluation["score_relevance"]
    fillers = evaluation["detect_filler_words"]
    star = evaluation.get("check_star_structure")

    matched = ", ".join(relevance["matched_keywords"]) or "None"

    missing = ", ".join(relevance["missing_keywords"]) or "None"

    feedback = (
        f"### {result['topic']} · {result['relevance_score']}%\n\n"
        f"{result['feedback']}\n\n"
        "---\n\n"
        f"**Matched concepts:** {matched}\n\n"
        f"**Missing concepts:** {missing}\n\n"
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


def submit_answer(answer, memory):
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
            INTERVIEW_BANK[index],
            answer.strip(),
        )

        report = session.generate_final_report()
        completed = memory.count() >= TOTAL_QUESTIONS

        return (
            memory,
            get_question(memory.count()),
            gr.update(value="", interactive=not completed),
            format_feedback(result),
            build_scorecard(session),
            *build_metrics(report),
            gr.update(interactive=not completed),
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

    history = "\n".join(
        f"- **{item['topic']}** — {item['score']}%"
        for item in report["performance_history"]
    )

    return (
        "## Interview Performance Report\n\n"
        f"**Questions completed:** "
        f"{report['total_questions']}/{TOTAL_QUESTIONS}\n\n"
        f"**Average relevance:** {report['average_relevance']}%\n\n"
        f"**Total potential fillers:** {report['total_fillers']}\n\n"
        "---\n\n"
        "### Strongest area\n\n"
        f"{strongest['topic']} — {strongest['score']}%\n\n"
        "### Weakest area\n\n"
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
    memory = SessionMemory()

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
        "",
        "",
        "",
    )


with gr.Blocks(title="InterviewIQ") as demo:
    memory_state = gr.State(value=SessionMemory)

    gr.Markdown("# InterviewIQ")
    gr.Markdown("Practice interviews, receive feedback and track your progress.")

    with gr.Row():
        with gr.Column():
            questions_metric = gr.Markdown(
                f"### 0/{TOTAL_QUESTIONS}\nQuestions answered"
            )

        with gr.Column():
            average_metric = gr.Markdown("### —\nAverage relevance")

        with gr.Column():
            filler_metric = gr.Markdown("### 0\nPotential fillers")

        with gr.Column():
            weakest_metric = gr.Markdown("### —\nWeakest area")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("## Interview")

            current_question = gr.Markdown(get_question(0))

            answer_box = gr.Textbox(
                label="Your answer",
                placeholder="Type your answer here...",
                lines=8,
                max_lines=15,
            )

            submit_button = gr.Button(
                "Submit Answer",
                variant="primary",
            )

        with gr.Column(scale=1):
            gr.Markdown("## AI Feedback")

            feedback_panel = gr.Markdown("Submit an answer to receive feedback.")

    gr.Markdown("## Live Scorecard")

    scorecard = gr.Dataframe(
        headers=[
            "Question ID",
            "Topic",
            "Relevance (%)",
            "Fillers",
        ],
        datatype=["str", "str", "number", "number"],
        value=[],
        interactive=False,
    )

    gr.Markdown("## Ask your AI Coach")

    coach_question = gr.Textbox(
        label="Ask about your performance",
        placeholder="What is my weakest area?",
        lines=2,
    )

    coach_button = gr.Button("Ask Coach")

    coach_response = gr.Markdown()

    with gr.Row():
        report_button = gr.Button(
            "Generate Final Report",
            variant="primary",
        )

        reset_button = gr.Button(
            "Restart Interview",
            variant="secondary",
        )

    final_report = gr.Markdown()

    submit_button.click(
        fn=submit_answer,
        inputs=[answer_box, memory_state],
        outputs=[
            memory_state,
            current_question,
            answer_box,
            feedback_panel,
            scorecard,
            questions_metric,
            average_metric,
            filler_metric,
            weakest_metric,
            submit_button,
            coach_response,
            final_report,
        ],
    )

    coach_button.click(
        fn=ask_coach,
        inputs=[coach_question, memory_state],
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
            memory_state,
            current_question,
            answer_box,
            feedback_panel,
            scorecard,
            questions_metric,
            average_metric,
            filler_metric,
            weakest_metric,
            submit_button,
            coach_question,
            coach_response,
            final_report,
        ],
    )


if __name__ == "__main__":
    demo.queue().launch(inbrowser=True)
