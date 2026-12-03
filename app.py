from pathlib import Path

import httpx
import streamlit as st

from policylens.search import MODES

API = "http://127.0.0.1:8104"
st.set_page_config(page_title="PolicyLens", layout="wide")
st.title("PolicyLens")
st.caption("Hybrid search and Q&A  /  Synthetic company policy library")
with st.sidebar:
    st.header("Search settings")
    as_of = st.date_input("As of", value=None)
    st.caption(
        "Dates in the question apply automatically. Undated questions use 31 December 2025."
    )
    region = st.selectbox(
        "Region",
        [None, "India", "UK", "Global"],
        format_func=lambda s: s or "Infer from question",
    )
    employee = st.selectbox(
        "Employee scope",
        [None, "permanent", "contractor"],
        format_func=lambda s: s or "Infer from question",
    )
    mode = st.selectbox("Retrieval", MODES)
    answer_mode = st.radio("Answer mode", ["extractive", "ollama"])
q = st.text_area(
    "Policy question",
    "What was the nightly hotel cap for an India domestic booking on 15 July 2025?",
)
body = dict(
    question=q,
    as_of=as_of.isoformat() if as_of else None,
    region=region,
    employee=employee,
    mode=mode,
    answer_mode=answer_mode,
)


def post(path, body):
    response = httpx.post(API + path, json=body, timeout=120, trust_env=False)
    if not response.is_success:
        raise ValueError(response.json().get("detail", response.text))
    return response.json()


try:
    if st.button("Find answer", type="primary"):
        a = post("/answer", body)
        st.subheader(a["status"].capitalize())
        st.caption(
            f"{a['answer_mode']} mode  /  {mode}  /  region: {a['filters']['region'] or 'all'}  /  employees: {a['filters']['employee'] or 'all'}  /  {', '.join(a['dates'])}"
        )
        st.text(a["text"])
        if a["warning"]:
            st.warning(a["warning"])
        for c in a["citations"]:
            with st.container(border=True):
                st.markdown(
                    f"**{c['date']} · {c['policy_id']} v{c['version']} · §{c['section']}**"
                )
                st.text(c["excerpt"])
                page = c["page"]
                url = f"{API}/source/{a['snapshot']}/{c['source']}"
                st.link_button(
                    f"Open page {page}" if page else "Open source",
                    url + (f"#page={page}" if page else ""),
                )
        if a["dates"]:
            with st.expander("Rankings, candidates and timing"):
                st.json(a["timings_ms"])
                r = post("/search", body)
                st.caption("Rankings from a second search")
                st.json(dict(candidates=r["candidates"], ranks=r["debug"]))
    st.divider()
    st.subheader("Compare retrieval")
    left, right = st.columns(2)
    modes = [
        left.selectbox("Left method", MODES),
        right.selectbox("Right method", MODES, index=2),
    ]
    if st.button("Compare passages"):
        for col, m in zip([left, right], modes):
            with col:
                r = post("/search", dict(body, mode=m))
                st.caption(str(r["filters"]))
                for h in r["hits"]:
                    st.markdown(f"**{h['date']} · {h['id']}**")
                    st.text(h["excerpt"])
except (httpx.HTTPError, ValueError) as e:
    st.error(str(e))


report = Path("reports/summary.md")
if report.is_file():
    with st.expander("Recorded benchmark"):
        st.markdown(report.read_text(encoding="utf-8"))
