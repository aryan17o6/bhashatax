import pytest

from bhashatax import can_romanize, romanize


@pytest.mark.parametrize(
    "native, roman",
    [
        ("नमस्ते दुनिया", "namaste duniya"),
        ("धन्यवाद", "dhanyavaad"),
        ("कमल", "kamal"),  # final schwa dropped
        ("समझना", "samajhna"),  # medial schwa dropped
        ("मैं आपकी मदद कर सकता हूँ।", "main aapki madad kar sakta hoon."),
        ("ज़रूरत", "zaroorat"),  # nukta
        ("संपर्क", "sampark"),  # anusvara before labial -> m
        ("ਪੰਜਾਬੀ ਸ਼ੇਰ", "panjaabi sher"),  # Gurmukhi tippi + nukta
        ("ਪੱਕਾ", "pakka"),  # Gurmukhi addak doubles the consonant
        ("வணக்கம் தமிழ்", "vanakkam tamizh"),  # Tamil zh
        ("తెలుగు", "telugu"),
        ("ಕನ್ನಡ", "kannada"),  # Dravidian scripts keep the final vowel
        ("മലയാളം", "malayaalam"),  # Malayalam anusvara -> m
        ("ગુજરાતી", "gujraati"),
    ],
)
def test_romanize_examples(native, roman):
    assert romanize(native) == roman


def test_leaves_other_text_alone():
    assert romanize("Order #123 is ready") == "Order #123 is ready"
    assert romanize("Hello दोस्त 42") == "Hello dost 42"
    urdu = "آپ کا آرڈر"
    assert romanize(urdu) == urdu  # Arabic script is not romanized


def test_indic_digits_and_danda():
    assert romanize("१२३।") == "123."


def test_output_is_ascii_for_brahmic_scripts():
    text = "আপনার অর্ডার পাঠানো হয়েছে ଆପଣଙ୍କ ଅର୍ଡର ডাক্তার"
    assert romanize(text).isascii()


def test_can_romanize():
    assert can_romanize("नमस्ते")
    assert not can_romanize("hello")
    assert not can_romanize("سلام")


def test_nfc_normalisation_does_not_duplicate_vowels():
    import unicodedata

    word = "ಕೈ"  # Kannada kai, decomposes into two marks
    assert romanize(unicodedata.normalize("NFD", word)) == romanize(word)
