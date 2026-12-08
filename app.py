import streamlit as st

from truthguard.demo_data import (
    DEMO_DOCUMENTS,
    DEMO_QUESTION_CATEGORIES,
)
from truthguard.pipeline import answer_question

st.set_page_config(page_title="TruthGuard", page_icon="🛡️", layout="wide")
st.title("TruthGuard")
st.caption("Evidence-aware conflict resolution for enterprise RAG")
st.info("Presentation prototype · Synthetic HR policy corpus · Not for production use")

with st.sidebar:
    st.header("Demo controls")
    question_mode = st.radio("Question", ["Example questions", "Custom question"])
    if question_mode == "Example questions":
        category = st.selectbox(
            "Question category",
            tuple(DEMO_QUESTION_CATEGORIES),
        )
        question = st.selectbox(
            "Choose a question",
            DEMO_QUESTION_CATEGORIES[category],
        )
    else:
        question = st.text_input(
            "Ask an HR policy question",
            placeholder="Enter a question about the loaded policies",
        )
    st.divider()
    st.caption(f"Loaded synthetic documents: {len(DEMO_DOCUMENTS)}")
    st.caption("Retrieval: local semantic model when available; keyword fallback otherwise.")
    st.caption("NLI: local DeBERTa model; model errors are reported in the verification trace.")

if st.button("Verify answer", type="primary", use_container_width=True):
    if not question.strip():
        st.warning("Enter a question before verifying.")
    else:
        try:
            with st.spinner("Retrieving evidence and checking for conflicts..."):
                result = answer_question(question.strip(), DEMO_DOCUMENTS)
        except Exception as error:
            st.error(f"TruthGuard could not process this question: {error}")
        else:
            st.subheader("TruthGuard result")
            status = result["status"]
            if status == "RESOLVED":
                st.success("Resolved — governing evidence identified")
            elif status == "HUMAN_REVIEW_REQUIRED":
                if result["conflict_detected"]:
                    st.warning("Conflict unresolved — human review required")
                else:
                    st.warning(
                        "No unique applicable source was established — human review required"
                    )
            else:
                st.info("Insufficient evidence — abstaining")

            if result.get("answer"):
                st.markdown(f"### {result['answer']}")
            st.write(result["reason"])

            left, right = st.columns(2)
            with left:
                st.markdown("#### Retrieved evidence")
                for item in result["evidence"]:
                    with st.expander(f"{item['document_id']} · {item['title']}"):
                        st.write(f"**Status:** {item['status']}")
                        st.write(f"**Scope:** {item['scope']}")
                        st.write(f"**Effective from:** {item['effective_from']}")
                        st.write(item["text"])
            with right:
                st.markdown("#### Verification trace")
                st.write(f"**Conflict detected:** {result['conflict_detected']}")
                st.write(f"**NLI outcome:** {result.get('nli_status', 'not run')}")
                st.write(
                    f"**Numeric check:** {result.get('numeric_status', 'not run')}"
                )
                st.write(f"**Verification method:** {result['verification_method']}")
                st.write(f"**Governing document:** {result.get('governing_document') or 'None'}")
                st.write(f"**Decision:** {status}")
                if result.get("checks"):
                    for check in result["checks"]:
                        st.write(f"- {check}")

st.divider()
st.caption("TruthGuard does not treat the newest document as automatically authoritative. It checks approval, scope, effective date and explicit supersession.")
