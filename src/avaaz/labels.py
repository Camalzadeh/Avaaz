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
    return "dynamic" if letter in DYNAMIC else "static"
