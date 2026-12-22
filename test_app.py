import pytest
from streamlit.testing.v1 import AppTest


@pytest.fixture
def page():
    """The page before any upload, showing the example data."""
    return AppTest.from_file("app.py", default_timeout=60).run()


def test_example_report_names_the_leak(page):
    page.button[0].click().run()
    assert not page.exception
    assert any("contract" in e.value for e in page.error)
    assert any("call" in i.value for i in page.info)


def test_marking_a_column_as_known_after_makes_it_a_problem(page):
    page.multiselect[0].select("call_length")
    page.button[0].click().run()
    assert not page.exception
    assert any("call" in e.value for e in page.error)
    scores = [float(m.value) for m in page.metric]
    assert scores[1] < scores[0]


def test_column_names_cannot_inject_markdown():
    from app import escape
    assert escape("![x](http://evil)") == r"\!\[x\]\(http\://evil\)"


def test_uploaded_file_survives_a_click(page):
    page.file_uploader[0].upload("mine.csv", b"size;sold\n" + b"1;no\n2;yes\n3;no\n4;yes\n" * 10, "text/csv").run()
    page.button[0].click().run()
    assert not page.exception
    assert list(page.dataframe[0].value.columns) == ["size", "sold"]
    assert any("exact copies" in w.value for w in page.warning)
