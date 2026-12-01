"""Offline tests for the heuristic brochure checks in brochure.evaluation."""

import pytest

from brochure.evaluation import check_brochure


def unsupported(text, context=""):
    return check_brochure(text, context).unsupported_terms


# ---------- words and first person ----------

def test_counts_words():
    assert check_brochure("one two  three\nfour", "").words == 4


def test_counts_first_person_but_not_the_country():
    check = check_brochure("We’re proud of our work. Join us. Sold in the US by hours.", "")
    assert check.first_person == 3


# ---------- promotions ----------

@pytest.mark.parametrize("text", [
    "Get 15% off today.", "The winter sale is on.", "A Black Friday event.",
    "Use promo code HELLO.", "Use this coupon.", "A limited-time offer.",
])
def test_finds_promotions(text):
    assert len(check_brochure(text, "").promotions) == 1


def test_normal_text_has_no_promotions():
    assert check_brochure("The company sells wholesale coffee.", "").promotions == []


# ---------- placeholders ----------

def test_finds_placeholders_but_not_links():
    text = "Write to [insert email] or see [the site](https://example.com)."
    assert check_brochure(text, "").placeholders == ["[insert email]"]


def test_disguised_email_is_not_a_placeholder():
    assert check_brochure("ed [at] example [dot] com", "").placeholders == []


# ---------- unsupported names ----------

def test_flags_an_invented_name():
    assert unsupported("They have cafes in Asia and Europe.", "Cafes in Asia") == ["Europe"]


@pytest.mark.parametrize("text", [
    "Coffee is sold here. Delivery is free! Returns too.",  # sentence starts
    "Coffee is sold\nDelivery is free",                     # line starts
    "- Espresso\n* Matcha\n1. Tea\n> Quoted",              # bullets and quotes
    "*Empowering every person.*",                           # Markdown marks
    "- **Coffee**: Ranging from light to dark",             # text after a label
    "- **Coffee:** Ranging from light to dark",
    "“Quality matters,” they say.",
    "## Culture and Careers\n## Products and Services",
])
def test_skips_words_capitalised_only_by_position(text):
    assert unsupported(text) == []


def test_drops_first_word_of_a_phrase_at_a_start():
    assert unsupported("Its Asia cafes are popular.", "asia") == []
    assert unsupported("Its Europe cafes are popular.", "asia") == ["Europe"]


def test_keeps_first_word_of_a_phrase_inside_a_sentence():
    assert unsupported("They work in New York today.") == ["New York"]


def test_comma_separates_names():
    assert unsupported("Cafes in Boston, Paris, Rome.", "Boston") == ["Paris", "Rome"]


def test_terms_are_unique_and_in_reading_order():
    assert unsupported("It is in Rome and 1999, and in Rome and Paris.") == ["Rome", "1999", "Paris"]


# ---------- accepted variations ----------

@pytest.mark.parametrize("text, context", [
    ("This is Azure’s cloud.", "Azure"),
    ("This is Azure cloud.", "Azure's"),
    ("Try the Signature Blends now.", "signature blend"),
    ("Try the Signature Blend now.", "Signature Blends"),
    ("They make Boxes and Batteries.", "box battery"),
    ("They sell several Apple TVs today.", "Apple TV"),
    ("Buy the Pour-Over set.", "pour over"),
    ("Buy the Pour Over set.", "pour-over"),
    ("It works with O’Reilly today.", "O'Reilly"),
    ("The CTO of Nebula.io spoke.", "CTO nebula.io"),
    ("It is in Tokyo Station today.", "station in Tokyo"),  # word-by-word support
])
def test_accepts_variations(text, context):
    assert unsupported(text, context) == []


def test_a_dot_inside_a_name_is_not_a_sentence_end():
    assert unsupported("It runs on .NET today.") == ["NET"]


def test_sentence_start_inside_quotes():
    assert unsupported("They care. “Quality” matters.") == []


def test_part_of_a_word_is_not_support():
    assert unsupported("It uses AI daily.", "he said so") == ["AI"]


# ---------- numbers ----------

def test_numbers_are_checked_even_at_a_start():
    assert unsupported("2021 was good.\n- 45 cafes") == ["2021", "45"]


def test_numbers_must_match_as_whole_values():
    assert unsupported("Ranging from the iPhone 16 up.", "the A16 chip and 160 models") == ["16"]


@pytest.mark.parametrize("text, context", [
    ("They have 1,000 cafes.", "1000 cafes"),
    ("They have 200+ products.", "over 200 products"),
    ("Call (408) 974-2042 now.", "(408) 974-2042"),
    ("It grew by 3.5% then.", "3.5 percent"),
])
def test_accepts_supported_numbers(text, context):
    assert unsupported(text, context) == []


def test_a_number_is_not_a_plural_of_another():
    assert unsupported("It began in the 1990s.", "1990") == ["1990s"]


def test_empty_brochure():
    check = check_brochure("", "some context")
    assert (check.words, check.first_person, check.promotions,
            check.placeholders, check.unsupported_terms) == (0, 0, [], [], [])
