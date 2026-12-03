import unicodedata

from avaaz.constants import Kind


LETTERS = (
    "A", "B", "C", "Ç", "D", "E", "Ə", "F", "G", "Ğ", "H", "X", "I", "İ", "J", "K",
    "Q", "L", "M", "N", "O", "Ö", "P", "R", "S", "Ş", "T", "U", "Ü", "V", "Y", "Z",
)
NUM_CLASSES = len(LETTERS)
LABEL_ID = {letter: i for i, letter in enumerate(LETTERS)}

DYNAMIC = frozenset({"Ç", "D", "G", "K", "Ö", "Ü", "Y", "Z"})
STATIC = tuple(letter for letter in LETTERS if letter not in DYNAMIC)

CONFUSABLE_PAIRS = (("C", "Ç"), ("O", "Ö"), ("U", "Ü"), ("Ş", "G"))


def kind(letter):
    return (Kind.DYNAMIC if letter in DYNAMIC else Kind.STATIC).value


def fix_letter(name):
    name = unicodedata.normalize("NFC", name)

    if name in LETTERS:
        return name

    try:
        fixed = name.encode("cp437").decode("utf-8")
        fixed = unicodedata.normalize("NFC", fixed)

        if fixed in LETTERS:
            return fixed

    except (UnicodeEncodeError, UnicodeDecodeError):
        pass

    raise ValueError(f"Unknown letter: {name}")
