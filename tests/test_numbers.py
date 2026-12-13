from __future__ import annotations

import pytest

from raglib.numbers import check_numbers, find_numbers


@pytest.mark.parametrize(
    "text, expected",
    [
        ("iki aštuoniolikos metų", {18}),
        ("vieną šimtą šešiasdešimt aštuonias valandas per keturias savaites", {168, 4}),
        ("trisdešimt dviejų valandų", {32}),
        ("praėjus trejiems metams", {3}),
        ("ne mažesnė kaip dvidešimt procentų", {20}),
        ("trijų mėnesių", {3}),
        ("keturiolika kalendorinių dienų", {14}),
        ("up to sixteen years, twenty-four hours, 6 months", {16, 24, 6}),
        ("one hundred and sixty hours", {160}),
        ("1,5 karto; 2.5 times; 50%", {1.5, 2.5, 50}),
        ("pusantro darbo užmokesčio dydžio", {1.5}),
        ("double the pay", {2}),
        ("one and a half times the pay", {1.5}),
    ],
)
def test_find_numbers_reads_digits_and_number_words(text, expected):
    assert find_numbers(text) == {float(value) for value in expected}


@pytest.mark.parametrize(
    "text",
    [
        "pagal 41 str. 3 dalį [41]",
        "according to Article 36 and paragraph 2",
        "126 straipsnio 2 dalyje",
        "įsigalioja 2026-11-01",
        "vienas iš tėvų",
        "one of the parents",
        "šeštadienį ir šimtmetį",
    ],
)
def test_find_numbers_skips_references_dates_and_common_words(text):
    assert find_numbers(text) == set()


def test_number_changed_by_the_model_is_caught():
    # The answer in the evaluation that said 16 where the law says eighteen.
    result = check_numbers(
        "Ne, asmenų iki 16 metų negalima skirti pasyviai budėti [113].",
        ["Pasyviai budėti negalima skirti asmenų iki aštuoniolikos metų."],
        "Ar galima septyniolikmetį skirti pasyviai budėti?",
    )
    assert result == {"ok": False, "numbers": ["16"], "unsupported": ["16"]}


def test_number_written_differently_from_the_law_is_accepted():
    result = check_numbers(
        "Paternity leave lasts 30 calendar days [137].",
        ["Tėvystės atostogos – trisdešimt kalendorinių dienų."],
    )
    assert result["ok"] is True
    assert result["numbers"] == ["30"]


def test_number_from_the_question_is_accepted():
    result = check_numbers(
        "Ne, 12 valandų yra daugiau nei leidžiama [114].",
        ["Darbo laikas negali viršyti dvylikos valandų per darbo dieną."],
        "Ar galima dirbti 13 valandų?",
    )
    assert result["ok"] is True


def test_answer_without_numbers_passes():
    assert check_numbers("Taip, gali [36].", ["Tekstas."]) == {
        "ok": True, "numbers": [], "unsupported": [],
    }
