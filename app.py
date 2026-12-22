"""DataSleuth web page. Start it with: streamlit run app.py"""
import io
import re
from pathlib import Path

import streamlit as st

from datasleuth import investigate, load

EXAMPLE = Path(__file__).with_name("example.csv")


def escape(text):
    """Show text from the CSV as plain text, so a file cannot add links or images to the page."""
    return re.sub(r"([\\`*_{}\[\]()#+\-!|<>~$:])", r"\\\1", str(text))


def main():
    st.set_page_config(page_title="DataSleuth", page_icon="🔎")
    st.title("🔎 DataSleuth")
    st.write("Can you trust this data to train a model? Find out before you train.")

    upload = st.file_uploader("Your CSV file", type="csv")
    if upload is None:
        st.caption("No file yet, so this is a made-up example: which bank clients will say yes to an offer?")
    try:
        df = load(io.BytesIO(upload.getvalue() if upload else EXAMPLE.read_bytes()))
    except ValueError as error:
        st.error(f"This file could not be read. {escape(error)}")
        return
    st.dataframe(df.head())

    columns = list(df.columns)
    target = st.selectbox("What do you want to predict?", columns, index=len(columns) - 1)
    known_after = st.multiselect(
        "Which columns do you only know after the outcome?",
        [c for c in columns if c != target],
        help="Example: the length of a call is unknown until the call is over.",
    )
    if not st.button("Investigate", type="primary"):
        return

    with st.spinner("Investigating..."):
        report = investigate(df, target, known_after)

    if report.score is not None:
        left, right = st.columns(2)
        left.metric(f"Score with every column ({report.metric})", f"{report.score:.2f}")
        if report.honest_score is not None:
            right.metric(f"Score without the problem columns ({report.metric})", f"{report.honest_score:.2f}")
        st.caption("1.00 is perfect. " + ("0.50 is a coin flip." if report.metric == "ROC AUC"
                                          else "0.00 is no better than guessing the average."))
    if not report.findings:
        st.success("Nothing suspicious found. That does not prove the data is perfect.")
    show = {"PROBLEM": st.error, "CHECK": st.info, "WARNING": st.warning}
    for f in report.findings:
        place = escape(f.column) if f.column is not None else "whole table"
        show[f.level](f"**{f.level}: {place}**  \n{escape(f.message)}  \n{escape(f.fix)}")


if __name__ == "__main__":
    main()
