from enum import Enum


class Source(str, Enum):
    KAGGLE = "kaggle"
    AZSLFS = "azslfs"
    AZSLD = "azsld"


class Media(str, Enum):
    IMAGE = "image"
    VIDEO = "video"


class Kind(str, Enum):
    STATIC = "static"
    DYNAMIC = "dynamic"


IMAGE_EXTS = frozenset({".jpg", ".jpeg"})
VIDEO_EXTS = frozenset({".mp4"})
