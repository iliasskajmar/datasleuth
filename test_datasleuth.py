import io

import numpy as np
import pandas as pd
import pytest

from datasleuth import investigate, load


def clean_data(rows=400):
    """Age has a real but modest effect on the target; job has none."""
    rng = np.random.default_rng(0)
    age = rng.normal(40, 10, rows)
    job = rng.choice(["teacher", "engineer", "nurse"], rows)
    bought = np.where(age + rng.normal(0, 15, rows) > 40, "yes", "no")
    return pd.DataFrame({"age": age, "job": job, "bought": bought})


def levels(report, column):
    return {f.level for f in report.findings if f.column == column}


def test_clean_data_has_no_findings():
    assert investigate(clean_data(), "bought").findings == []


@pytest.mark.parametrize("leak", [
    lambda bought: (bought == "yes").astype(int),
    lambda bought: bought.map({"yes": "contract signed", "no": "none"}),
    lambda bought: pd.Series(1.0, bought.index).where(bought == "yes"),
], ids=["number", "text", "only filled in for yes"])
def test_column_that_reveals_the_target_is_a_problem(leak):
    df = clean_data()
    df["leak"] = leak(df["bought"])
    assert "PROBLEM" in levels(investigate(df, "bought"), "leak")


def test_leak_is_found_when_the_target_is_a_number():
    df = clean_data().drop(columns="bought")
    df["price"] = np.random.default_rng(1).normal(100, 20, len(df))
    df["price_with_tax"] = df["price"] * 1.2
    report = investigate(df, "price")
    assert levels(report, "price_with_tax") == {"PROBLEM"}
    assert levels(report, "age") == set()


def test_strong_column_is_a_question_not_an_accusation():
    df = clean_data()
    noise = np.random.default_rng(2).normal(0, 1, len(df))
    df["call_length"] = (df["bought"] == "yes") * 1.8 + noise
    assert levels(investigate(df, "bought"), "call_length") == {"CHECK"}


def test_column_known_after_the_outcome_is_a_problem_and_lowers_the_score():
    df = clean_data()
    noise = np.random.default_rng(2).normal(0, 1, len(df))
    df["call_length"] = (df["bought"] == "yes") * 1.8 + noise
    report = investigate(df, "bought", known_after=["call_length"])
    assert levels(report, "call_length") == {"PROBLEM"}
    assert report.honest_score < report.score - 0.05


def test_no_honest_score_when_every_column_is_suspicious():
    df = clean_data()[["age", "bought"]]
    report = investigate(df, "bought", known_after=["age"])
    assert report.score is not None
    assert report.honest_score is None


def test_warns_about_duplicate_rows():
    df = clean_data()
    df = pd.concat([df, df.head(12)])
    messages = [f.message for f in investigate(df, "bought").findings]
    assert messages == ["12 rows are exact copies of another row."]


def test_warns_about_missing_values():
    df = clean_data()
    df.loc[:39, "job"] = None
    report = investigate(df, "bought")
    assert levels(report, "job") == {"WARNING"}
    assert "10.0%" in report.findings[0].message


def test_warns_about_constant_column():
    df = clean_data().assign(country="MA")
    assert levels(investigate(df, "bought"), "country") == {"WARNING"}


def test_warns_about_id_column():
    df = clean_data()
    df["client_id"] = range(1000, 1000 + len(df))
    assert levels(investigate(df, "bought"), "client_id") == {"WARNING"}


def test_warns_about_rare_class():
    df = clean_data()
    df["bought"] = ["yes"] * 20 + ["no"] * (len(df) - 20)
    assert "WARNING" in levels(investigate(df, "bought"), "bought")


def test_rows_without_a_target_are_reported_and_skipped():
    df = clean_data()
    df.loc[:9, "bought"] = None
    report = investigate(df, "bought")
    assert levels(report, "bought") == {"WARNING"}
    assert report.score is not None


@pytest.mark.parametrize("target", [
    ["yes"] * 400,
    ["yes"] * 398 + ["no"] * 2,
    [None] * 400,
], ids=["one value", "two rows in a class", "empty"])
def test_target_that_cannot_be_learned_is_a_problem(target):
    report = investigate(clean_data().assign(bought=target), "bought")
    assert "PROBLEM" in levels(report, "bought")
    assert report.score is None


@pytest.mark.parametrize("text", ["age,job\n41,nurse\n35,cook\n", "age;job\n41;nurse\n35;cook\n"])
def test_load_accepts_comma_and_semicolon(text):
    assert list(load(io.BytesIO(text.encode())).columns) == ["age", "job"]


def test_load_accepts_non_utf8_text():
    df = load(io.BytesIO("name,age\nZoé,41\n".encode("latin-1")))
    assert df["name"][0] == "Zoé"


@pytest.mark.parametrize("content", [b"", b"age,job\n"], ids=["empty file", "header only"])
def test_load_refuses_a_file_without_rows(content):
    with pytest.raises(ValueError, match="no rows"):
        load(io.BytesIO(content))


def test_warns_about_id_column_in_random_order():
    df = clean_data()
    df["client_id"] = np.random.default_rng(3).permutation(len(df))
    assert levels(investigate(df, "bought"), "client_id") == {"WARNING"}


def test_amount_paid_is_not_mistaken_for_an_id():
    df = clean_data()
    df["amount_paid"] = np.random.default_rng(3).permutation(len(df))
    assert levels(investigate(df, "bought"), "amount_paid") == set()


def test_strong_column_is_measured_correctly_on_a_large_table():
    # Its true ROC AUC is 0.80. A tree that memorises noise measures it below 0.75.
    df = clean_data(20_000)
    df["call_length"] = (df["bought"] == "yes") * 1.19 + np.random.default_rng(2).normal(0, 1, len(df))
    assert levels(investigate(df, "bought"), "call_length") == {"CHECK"}


def test_strong_column_is_measured_correctly_for_a_large_number_target():
    # Its true R² is 0.55.
    rng = np.random.default_rng(4)
    size = rng.normal(0, 1, 20_000)
    df = pd.DataFrame({"size": size, "price": size + rng.normal(0, 0.9, 20_000)})
    assert levels(investigate(df, "price"), "size") == {"CHECK"}


def test_warns_about_words_that_mean_missing():
    df = clean_data()
    df.loc[:39, "job"] = "Unknown"
    report = investigate(df, "bought")
    assert levels(report, "job") == {"WARNING"}
    assert "10.0%" in report.findings[0].message
