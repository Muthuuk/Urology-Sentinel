"""Research-use notice shown before the tool opens.

Visitors must tick a box and press a button before any screen of the tool appears, and a short
reminder stays at the top afterwards. This is a notice, not a security control: it tells people
what the tool is and is not, so that nobody mistakes a research prototype for a clinical product.
"""
import gradio as gr

POINTS = (
    "This is a **research prototype**. It is not a finished product and not an approved medical device.",
    "It must **not** be used to make decisions about real patients.",
    "**Do not enter real patient details.** Use only the built-in example cases or invented details.",
    "The clinical rules and models inside are illustrative and have not been checked by specialists. "
    "Results can be wrong.",
    "By continuing you confirm that you are a healthcare professional, student or researcher trying "
    "the tool for learning or feedback only.",
    "Anonymous visit counts and button clicks are collected to see how the app is used (no cookies, no personal data).",
)

BANNER_HTML = ("<div style='background:#fbe7c3;color:#5c3a00;border-radius:8px;padding:8px 14px;"
               "font-weight:600;margin:0 0 8px 0'>Research prototype. Not for patient care. "
               "Do not enter real patient details.</div>")


def notice_text(tool_name: str) -> str:
    lines = "\n".join(f"{i}. {p}" for i, p in enumerate(POINTS, 1))
    return (f"# {tool_name}: please read before you start\n\n{lines}\n\n"
            "Nothing you do here should replace clinical judgement, local guidance or a pharmacist's advice.")


def _accept(ticked: bool):
    if not ticked:
        gr.Warning("Please tick the box to confirm you have read and accept the points.")
        return gr.update(), gr.update()
    return gr.update(visible=False), gr.update(visible=True)


def open_gate(tool_name: str, banner: bool = True):
    """Call as the first line inside ``with gr.Blocks()``.

    Shows the notice and returns the (hidden) column that holds the rest of the tool. Everything
    created after this call goes inside that column until ``close_gate`` is called.
    """
    with gr.Column(visible=True) as gate:
        gr.Markdown(notice_text(tool_name))
        ticked = gr.Checkbox(label="I have read and accept the points above.", value=False)
        go = gr.Button("Accept and continue", variant="primary")
    main = gr.Column(visible=False)
    main.__enter__()
    if banner:
        gr.HTML(BANNER_HTML)
    go.click(_accept, ticked, [gate, main])
    return main


def close_gate(main) -> None:
    """Call as the last line inside ``with gr.Blocks()``."""
    main.__exit__(None, None, None)
