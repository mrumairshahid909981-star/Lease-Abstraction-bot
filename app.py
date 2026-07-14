
import json
import os
import tempfile

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# IMPORTANT: load_dotenv() must run BEFORE importing src.extractor / src.rag_chatbot,
# since those modules read EXTRACTION_MODEL / CHATBOT_MODEL from the environment at
# import time. Importing them before .env is loaded silently locks in their fallback
# defaults instead of your real .env values.
load_dotenv()

from src import database
from src.critical_dates import get_portfolio_critical_dates
from src.extractor import extract_lease, ExtractionError
from src.pdf_parser import extract_chunks, full_text_with_pages
from src.rag_chatbot import index_lease, answer_question
from src.validator import apply_validation

database.init_db()

st.set_page_config(page_title="Lease Abstraction Bot", layout="wide")
st.title("📄 Lease Abstraction Chatbot")

# Each feature resolves its own token: a dedicated token if set, otherwise the
# shared HF_API_TOKEN as fallback. This lets you use one token for everything,
# or two separate tokens (e.g. for separate usage tracking/limits) -- see
# .env.example for details.
shared_key = os.environ.get("HF_API_TOKEN", "")
extraction_key = os.environ.get("HF_EXTRACTION_API_TOKEN") or shared_key
chatbot_key = os.environ.get("HF_CHATBOT_API_TOKEN") or shared_key

api_key = extraction_key  # used for the extraction tab's enable/disable check

if not extraction_key and not chatbot_key:
    st.error(
        "No HF_API_TOKEN found. Copy `.env.example` to `.env` and add your Hugging "
        "Face token, then restart the app."
    )

tab_upload, tab_review, tab_chat, tab_dashboard = st.tabs(
    [" Upload & Extract", " Review Abstraction", "💬 Ask This Lease",
     " Critical Dates Dashboard"]
)


# TAB 1: Upload & Extract

with tab_upload:
    st.subheader("Upload a lease PDF")
    uploaded = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        st.info(f"Uploaded: **{uploaded.name}**")

        if st.button("Run Extraction", type="primary", disabled=not api_key):
            with st.spinner("Parsing PDF..."):
                chunks = extract_chunks(tmp_path)
                lease_text = full_text_with_pages(tmp_path)

            st.success(f"Parsed {len(chunks)} sections from the document.")

            with st.spinner("Extracting structured data with Claude..."):
                try:
                    data = extract_lease(lease_text, filename=uploaded.name, chunks=chunks)
                    data = apply_validation(data)
                    lease_id = database.save_lease(data)
                    st.session_state["last_lease_id"] = lease_id

                    with st.spinner("Indexing lease for chatbot Q&A..."):
                        index_lease(lease_id, chunks)

                    st.success(
                        f"Extraction complete! Lease ID: `{lease_id}`. "
                        f"Go to **Review Abstraction** or **Ask This Lease** tabs."
                    )
                except ExtractionError as e:
                    st.error(str(e))

    st.divider()
    st.subheader("Previously uploaded leases")
    leases = database.list_leases()
    if leases:
        df = pd.DataFrame(leases)
        st.dataframe(df, use_container_width=True)

        st.markdown("#### Delete a stored lease")
        delete_options = {
            f"{l['tenant_name'] or 'Unknown'} — {l['filename']} ({l['lease_id'][:8]})": l["lease_id"]
            for l in leases
        }
        col_del1, col_del2 = st.columns([3, 1])
        delete_label = col_del1.selectbox(
            "Select a lease to delete", list(delete_options.keys()), key="delete_lease_select"
        )
        if col_del2.button("🗑️ Delete", type="secondary"):
            database.delete_lease(delete_options[delete_label])
            st.success(f"Deleted: {delete_label}")
            st.rerun()
    else:
        st.caption("No leases uploaded yet.")


#  Review Abstraction

with tab_review:
    st.subheader("Review & edit an abstraction")
    leases = database.list_leases()
    if not leases:
        st.caption("Upload and extract a lease first.")
    else:
        options = {f"{l['tenant_name'] or 'Unknown'} — {l['filename']} ({l['lease_id'][:8]})": l["lease_id"]
                   for l in leases}
        PLACEHOLDER = "-- Select a lease --"
        chosen_label = st.selectbox("Select a lease", [PLACEHOLDER] + list(options.keys()), index=0)

        if chosen_label == PLACEHOLDER:
            st.caption("No lease selected -- pick one above to view or edit its data.")
        else:
            lease_id = options[chosen_label]
            data = database.get_lease(lease_id)

            st.markdown("### Property")
            c1, c2, c3, c4 = st.columns(4)
            data["property"]["address"] = c1.text_input("Address", data["property"].get("address", ""))
            data["property"]["suite"] = c2.text_input("Suite", data["property"].get("suite", ""))
            data["property"]["square_footage"] = c3.text_input("Sq Ft", data["property"].get("square_footage", ""))
            data["property"]["lease_type"] = c4.text_input("Lease Type", data["property"].get("lease_type", ""))

            st.markdown("### Parties")
            c1, c2, c3, c4 = st.columns(4)
            data["parties"]["landlord"] = c1.text_input("Landlord", data["parties"].get("landlord", ""))
            data["parties"]["tenant_legal_name"] = c2.text_input("Tenant (Legal Name)", data["parties"].get("tenant_legal_name", ""))
            data["parties"]["tenant_dba"] = c3.text_input("Tenant DBA", data["parties"].get("tenant_dba", ""))
            data["parties"]["guarantor"] = c4.text_input("Guarantor", data["parties"].get("guarantor", ""))

            st.markdown("### Term")
            c1, c2, c3 = st.columns(3)
            data["term"]["commencement_date"] = c1.text_input("Commencement Date", data["term"].get("commencement_date", ""))
            data["term"]["expiration_date"] = c2.text_input("Expiration Date", data["term"].get("expiration_date", ""))
            data["term"]["term_length_months"] = c3.text_input("Term Length (months)", data["term"].get("term_length_months", ""))

            st.markdown("### Rent Schedule")
            if data["rent_schedule"]:
                st.dataframe(pd.DataFrame(data["rent_schedule"]), use_container_width=True)
            else:
                st.caption("No rent schedule extracted.")

            st.markdown("### Escalations")
            st.write(data["escalations"])

            st.markdown("### CAM")
            st.write(data["cam"])

            st.markdown("### Renewal Options")
            if data["renewal_options"]:
                st.dataframe(pd.DataFrame(data["renewal_options"]), use_container_width=True)
            else:
                st.caption("No renewal options extracted.")

            st.markdown("### Termination Rights")
            if data["termination_rights"]:
                st.dataframe(pd.DataFrame(data["termination_rights"]), use_container_width=True)
            else:
                st.caption("None extracted.")

            st.markdown("### Insurance")
            st.write(data["insurance"])

            st.markdown("### Default")
            st.write(data["default"])

            st.markdown("### Critical Dates")
            if data["critical_dates"]:
                st.dataframe(pd.DataFrame(data["critical_dates"]), use_container_width=True)
            else:
                st.caption("None extracted.")

            st.markdown("### ⚠️ Risk Summary")
            if data["risk_summary"]:
                risk_df = pd.DataFrame(data["risk_summary"])
                def _color(row):
                    colors = {"high": "background-color: #ffcccc",
                              "medium": "background-color: #fff3cd",
                              "low": "background-color: #d4edda"}
                    return [colors.get(row["severity"], "")] * len(row)
                st.dataframe(risk_df.style.apply(_color, axis=1), use_container_width=True)
            else:
                st.caption("No risk flags.")

            if st.button("💾 Save Edits"):
                database.save_lease(data, lease_id=lease_id)
                st.success("Saved.")


#  Chatbot Q&A

with tab_chat:
    st.subheader("Ask a question about a specific lease")
    if not chatbot_key:
        st.warning("No chatbot token configured. Set HF_CHATBOT_API_TOKEN or "
                   "HF_API_TOKEN in your .env file.")
    leases = database.list_leases()
    if not leases:
        st.caption("Upload and extract a lease first.")
    else:
        options = {f"{l['tenant_name'] or 'Unknown'} — {l['filename']} ({l['lease_id'][:8]})": l["lease_id"]
                   for l in leases}
        chosen_label = st.selectbox("Lease to ask about", list(options.keys()), key="chat_lease_select")
        lease_id = options[chosen_label]

        if "chat_history" not in st.session_state:
            st.session_state["chat_history"] = {}
        st.session_state["chat_history"].setdefault(lease_id, [])

        for msg in st.session_state["chat_history"][lease_id]:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if msg.get("sources"):
                    src_str = ", ".join(f"p.{s['page']} ({s['section']})" for s in msg["sources"])
                    st.caption(f"Sources: {src_str}")

        question = st.chat_input("e.g. What's the renewal notice deadline?")
        if question and chatbot_key:
            st.session_state["chat_history"][lease_id].append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.write(question)

            with st.spinner("Thinking..."):
                result = answer_question(lease_id, question, chatbot_key)

            st.session_state["chat_history"][lease_id].append({
                "role": "assistant", "content": result["answer"], "sources": result["sources"]
            })
            with st.chat_message("assistant"):
                st.write(result["answer"])
                if result["sources"]:
                    src_str = ", ".join(f"p.{s['page']} ({s['section']})" for s in result["sources"])
                    st.caption(f"Sources: {src_str}")


#  Critical Dates Dashboard

with tab_dashboard:
    st.subheader("Critical Dates")

    all_leases = database.list_leases()
    if not all_leases:
        st.caption("No leases uploaded yet -- upload and extract one first.")
        rows = []
    else:
        lease_options = {
            f"{l['tenant_name'] or 'Unknown'} — {l['filename']} ({l['lease_id'][:8]})": l["lease_id"]
            for l in all_leases
        }
        selected_labels = st.multiselect(
            "Which leases should this dashboard include?",
            list(lease_options.keys()),
            default=list(lease_options.keys()),
            help="Deselect leases you don't want mixed into these results -- e.g. old "
                 "or unrelated files from a previous session.",
        )
        selected_ids = [lease_options[label] for label in selected_labels]

        if not selected_ids:
            st.caption("No leases selected -- pick one or more above to see their critical dates.")
            rows = []
        else:
            rows = get_portfolio_critical_dates(lease_ids=selected_ids)

    if rows:
        df = pd.DataFrame(rows)

        urgency_colors = {
            "urgent": "background-color: #ffcccc",
            "upcoming": "background-color: #fff3cd",
            "watch": "background-color: #cce5ff",
            "future": "background-color: #d4edda",
            "past": "background-color: #e2e3e5",
            "unknown": "",
        }

        def _row_color(row):
            return [urgency_colors.get(row["urgency"], "")] * len(row)

        st.dataframe(df.style.apply(_row_color, axis=1), use_container_width=True)

        urgent_count = len(df[df["urgency"] == "urgent"])
        if urgent_count:
            st.warning(f"⏰ {urgent_count} critical date(s) within the next 30 days.")