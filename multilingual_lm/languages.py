"""The 41 languages of Wiki-40B, with a coarse label for how they build words."""

MORPHOLOGY = {
    "고립어": ["zh-cn", "zh-tw", "vi", "th"],
    "교착어": ["ko", "ja", "tr", "fi", "et", "hu", "id", "ms", "tl"],
    "굴절어": ["en", "nl", "de", "da", "no", "sv", "fr", "it", "es", "pt", "ca", "ro", "pl", "cs", "sk", "sl",
            "hr", "sr", "bg", "ru", "uk", "lt", "lv", "el", "fa", "hi"],
    "내적 굴절어": ["ar", "he"],
}
TYPE_OF = {code: label for label, codes in MORPHOLOGY.items() for code in codes}
LANGUAGES = sorted(TYPE_OF)
