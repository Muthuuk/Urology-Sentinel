"""A shareable web app (Gradio) built on the same services as the notebook screens.

In Colab: ``demo = build_app(screening, clinical); demo.launch(share=True)`` gives a temporary
public link (about 72 hours) that colleagues can open in a browser, which is useful for
demonstrations and usability testing. Do not enter real patient data into a shared link.
"""

from __future__ import annotations

import pathlib
import gradio as gr
import matplotlib.pyplot as plt

from . import DISCLAIMER
from .service import ClinicalService, ScreeningService


# Shared clinician feedback form for all five AI agent apps; this link pre-selects "UroSentinel" in question 1.
FEEDBACK_FORM_URL = ("https://forms.cloud.microsoft/Pages/ResponsePage.aspx?id=avQQIp-I0UecSYeCHmv1UQ3bz4pAts1IrL2vItohW7FUM1FKN0JERjNON0lPSEpMWU5CSFVDSzY1VS4u"
                     "&r2f3eb0c5080a474b989b28d08591d169=%22UroSentinel%22")


# Anonymous usage counting with GoatCounter (goatcounter.com): page visits and button clicks for each app,
# with no cookies and no personal data. Visits are counted as "<app>/home" and clicks as "<app>/click/<button label>".
GOATCOUNTER_URL = "https://muthu-ai-apps.goatcounter.com/count"


def usage_head(app_key: str) -> str:
    """Script tags for the page <head> that count visits and button clicks for this app."""
    return ("<script>window.goatcounter={path:function(p){return '" + app_key + "'+(p==='/'?'/home':p);}};"
            "document.addEventListener('click',function(e){var b=e.target.closest&&e.target.closest('button,a');"
            "if(!b||!window.goatcounter||!window.goatcounter.count)return;"
            "var t=(b.innerText||b.getAttribute('aria-label')||'').replace(/\\s+/g,' ').trim().slice(0,60);"
            "if(t)window.goatcounter.count({path:'" + app_key + "/click/'+t,title:t,event:true});});</script>"
            '<script data-goatcounter="' + GOATCOUNTER_URL + '" async src="https://gc.zgo.at/count.js"></script>')


def usage_blocks_kw(app_key: str) -> dict:
    """Gradio 4 and 5 take extra <head> tags in gr.Blocks(); Gradio 6 takes them in launch() (see usage_launch_patch)."""
    import inspect
    return {"head": usage_head(app_key)} if "head" in inspect.signature(gr.Blocks.__init__).parameters else {}


def usage_launch_patch(demo, app_key: str) -> None:
    """On Gradio 6, add the counting tags to every demo.launch() call, wherever the app is launched from."""
    import inspect
    if "head" not in inspect.signature(gr.Blocks.launch).parameters:
        return
    original = demo.launch

    def launch(*args, **kwargs):
        kwargs["head"] = (kwargs.get("head") or "") + usage_head(app_key)
        return original(*args, **kwargs)
    demo.launch = launch


# ---------------------------------------------------------------------------
# My blood test results: a shared widget (bloodtests.js, next to this file) that reads a PDF or photo of a
# blood test report, or typed numbers, and explains each result in plain English. It runs entirely in the
# user's browser: the report is never uploaded to this server, saved or sent anywhere.
_BLOODTESTS_JS = pathlib.Path(__file__).with_name("bloodtests.js")


def bloodtest_head() -> str:
    """The widget's script for the page head (empty if the file is missing, so the app still starts)."""
    try:
        code = _BLOODTESTS_JS.read_text(encoding="utf-8")
    except OSError:
        return ""
    return "<script>" + code.replace("</script", "<\\/script") + "\nBloodTests.autoMount();</script>"


def bloodtest_panel(app_key: str):
    """Place the widget here; the script in the page head fills it in when it appears on screen."""
    return gr.HTML(f'<div class="bt-root" data-app="{app_key}" style="--bt-accent:#B03A2E"></div>')


_usage_head_counting = usage_head


def usage_head(app_key: str) -> str:  # noqa: F811 - the counting tags plus the blood test widget
    return _usage_head_counting(app_key) + bloodtest_head()

# Shared video for all the AI agent apps: why AI agents, their benefits and safety, shown with Trust-Sentinel.
# Set to "" to hide the panel. Uses youtube-nocookie.com so no tracking cookies are set until the viewer presses play.
WHY_AGENTS_VIDEO_ID = "k60rONKJUDI"
# This app's own guided tour, shown open near the top of the app ("" hides it).
TOUR_VIDEO_ID = "XStp36CooY8"


def video_html(video_id: str, title: str) -> str:
    """A responsive 16:9 YouTube player with a plain link underneath, in case a network blocks embedded video."""
    return ('<div style="max-width:760px;margin:0 auto"><div style="position:relative;padding-top:56.25%">'
            f'<iframe src="https://www.youtube-nocookie.com/embed/{video_id}?rel=0" title="{title}" loading="lazy" '
            'allow="encrypted-media; picture-in-picture; fullscreen" allowfullscreen '
            'style="position:absolute;inset:0;width:100%;height:100%;border:0;border-radius:10px"></iframe></div>'
            f'<p style="text-align:center">Cannot see the video? <a href="https://youtu.be/{video_id}" target="_blank" '
            'rel="noopener">Watch it on YouTube</a>.</p></div>')


def build_app(screening: ScreeningService, clinical: ClinicalService):
    import gradio as gr

    def patient(age, sex, height, weight, diabetes, kidney, stress, nocturia):
        f = screening.to_features(age, sex, height, weight, diabetes, kidney, stress, nocturia)
        r = screening.predict(f)
        text = (f"### {r['band'].title()} likelihood\n{r['message']}\n\n"
                f"Out of 100 people giving similar answers, about **{r['per_100']}** reported this kind of leak.\n\n"
                "**What affected your result most**\n" + "\n".join(f"- {t}" for t in r["explanation"]) +
                "\n\n**What you can do**\n" + "\n".join(f"- {t}" for t in r["advice"]) + f"\n\n_{DISCLAIMER}_")
        return text

    def clinician(age, female, freq, urg, noct, pain, qol, dur, pvr, uti, fever, dysuria, haem, nitrite, neuro, weak):
        x = {"Age": age, "Female": 1.0 if female == "Female" else 0.0, "Frequency_Score": freq, "Urgency_Score": urg,
             "Nocturia_Score": noct, "Pain_Score": pain, "QoL_Impact_Score": qol, "Duration_Months": dur,
             "PVR_ml": pvr, "Recurrent_UTI_Count": uti, "Fever": float(fever), "Dysuria": float(dysuria),
             "Haematuria": float(haem), "Nitrite_Positive": float(nitrite), "Neuro_History": float(neuro),
             "Weak_Stream": float(weak)}
        r = clinical.predict(x)
        md = ("".join(f"**RED FLAG:** {f}\n\n" for f in r["red_flags"]) +
              # No percentage in the headline when it could mislead: possible infection, or no similar past patients.
              (f"### Closest pattern only: {r['suggestion']} (not confirmed)\n" if r["caution"] or r["rough_set"]["status"] == "unseen"
               else f"### Suggestion: {r['suggestion']} ({r['probabilities'][r['suggestion']]:.0%})\n") +
              f"**Triage:** {r['triage']}\n\n"
              f"**Rough set:** {r['rough_set']['status']} ({r['rough_set']['matches']} similar past patients)\n\n"
              f"**Guideline pointer:** {r['guideline']}\n\n"
              f"**SHAP and LIME agree on {r['agreement']:.0%} of the top 3 reasons.** Main reasons (SHAP, model units):\n\n" +
              "\n".join(f"- {t}" for t in r["explanation"]) + f"\n\n_{DISCLAIMER}_")
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.barh(list(r["probabilities"])[::-1], list(r["probabilities"].values())[::-1], color="#0B6E99")
        for i, v in enumerate(list(r["probabilities"].values())[::-1]):
            ax.text(min(v + 0.02, 0.9), i, f"{v:.0%}", va="center", fontsize=9)
        ax.set_xlim(0, 1); ax.set_title("Probability by condition"); plt.tight_layout()
        return md, fig

    from .consent import close_gate, open_gate

    with gr.Blocks(title="UroSentinel", **usage_blocks_kw("urosentinel")) as demo:
        usage_launch_patch(demo, "urosentinel")
        main = open_gate("UroSentinel")   # research-use notice before anything else
        gr.Markdown(f"# UroSentinel: explainable bladder health support\n_{DISCLAIMER}_")
        gr.Button("💬 Give feedback (short anonymous form)", link=FEEDBACK_FORM_URL, variant="secondary", size="sm")
        if TOUR_VIDEO_ID:
            with gr.Accordion("▶ New here? Watch the guided tour (under 2 minutes)", open=True):
                gr.HTML(video_html(TOUR_VIDEO_ID, "UroSentinel: guided tour"))
        if WHY_AGENTS_VIDEO_ID:
            with gr.Accordion("▶ Why AI agents? Benefits and safety, with Trust-Sentinel", open=False):
                gr.HTML(video_html(WHY_AGENTS_VIDEO_ID, "Why AI agents? Benefits and safety, with Trust-Sentinel"))
        with gr.Tab("Patient check"):
            inp = [gr.Slider(20, 90, 55, step=1, label="Age"), gr.Radio(["Female", "Male"], value="Female", label="Sex"),
                   gr.Slider(130, 210, 165, step=1, label="Height (cm)"), gr.Slider(35, 200, 75, step=1, label="Weight (kg)"),
                   gr.Radio(["No", "Borderline", "Yes"], value="No", label="Diabetes"),
                   gr.Checkbox(label="Weak or failing kidneys"), gr.Checkbox(label="Leak when coughing, sneezing or lifting"),
                   gr.Slider(0, 5, 1, step=1, label="Times up at night to pass urine (5 = 5+)")]
            gr.Button("See my result", variant="primary").click(patient, inp, gr.Markdown())
        with gr.Tab("Clinician"):
            s = lambda l, v: gr.Slider(0, 10, v, step=1, label=l)
            inp2 = [gr.Slider(18, 95, 58, step=1, label="Age"), gr.Radio(["Female", "Male"], value="Female", label="Sex"),
                    s("Frequency", 7), s("Urgency", 8), s("Nocturia", 6), s("Bladder pain", 2), s("QoL impact", 6),
                    gr.Number(24, label="Duration (months)"), gr.Number(40, label="Post-void residual (ml)"),
                    gr.Slider(0, 12, 0, step=1, label="UTIs in past year"),
                    gr.Checkbox(label="Fever"), gr.Checkbox(label="Dysuria"), gr.Checkbox(label="Visible haematuria"),
                    gr.Checkbox(label="Nitrite positive"), gr.Checkbox(label="Neurological condition"), gr.Checkbox(label="Weak stream")]
            gr.Button("Assess", variant="primary").click(clinician, inp2, [gr.Markdown(), gr.Plot()])
        with gr.Tab("🩸 My blood tests"):
            bloodtest_panel("urosentinel")
        with gr.Tab("Feedback"):
            gr.Markdown("Your view matters most on **usefulness** and **what a real tool would need**. The feedback "
                        "form takes about 5-10 minutes, is anonymous and opens in a new tab with UroSentinel already "
                        "selected. Please do not enter any patient information.")
            gr.Button("💬 Give feedback (Microsoft Form)", link=FEEDBACK_FORM_URL, variant="primary")
        close_gate(main)
    return demo
