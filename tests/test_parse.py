from yaad.search import norm, parse


def test_speech_wrappers():
    assert parse("when someone said get lost") == ("speech", "get lost")
    assert parse("someone shouting let's go") == ("speech", "let's go")
    assert parse("the clip where she says “xin chào”") == ("speech", "xin chào")


def test_sign_wrappers():
    assert parse("a sign that says Pho 24") == ("ocr", "pho 24")
    assert parse("menu with the words banh mi") == ("ocr", "banh mi")
    assert parse("the board reading NO PARKING") == ("ocr", "no parking")


def test_plain_descriptions_are_not_parsed():
    assert parse("menu with prices") is None  # bare "with" means a description
    assert parse("sunset from a boat") is None
    assert parse("street food at night") is None


def test_quoted_phrase_without_wrapper():
    assert parse('"Hoi An"') == (None, "hoi an")


def test_norm_keeps_indic_marks_and_unifies_apostrophes():
    assert norm("दोस्तों के साथ") == "दोस्तों के साथ"
    assert norm("Let’s  GO!!") == "let's go"
    assert norm("Bãi Biển") == "bãi biển"


def test_concept_expansion():
    from yaad.concepts import expand

    assert "beer at a bar" in expand("drinks at a bar")
    assert all("food" not in v or "street" not in v for v in expand("street food at night"))
    assert expand("street food at night")[0] == "a food stall at night"
    assert expand("a quiet moment") == []
