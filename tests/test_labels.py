from avaaz.labels import CONFUSABLE_PAIRS, DYNAMIC, LABEL_ID, LETTERS, NUM_CLASSES, STATIC, kind


def test_alphabet():
    assert NUM_CLASSES == 32
    assert len(set(LETTERS)) == 32
    assert [LABEL_ID[letter] for letter in LETTERS] == list(range(32))


def test_static_dynamic_split():
    assert len(DYNAMIC) == 8
    assert len(STATIC) == 24
    assert DYNAMIC <= set(LETTERS)
    assert kind("Ç") == "dynamic"
    assert kind("C") == "static"


def test_pairs_are_letters():
    for a, b in CONFUSABLE_PAIRS:
        assert a in LABEL_ID and b in LABEL_ID
