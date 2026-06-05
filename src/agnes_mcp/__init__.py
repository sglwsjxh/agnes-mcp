__version__ = "1.0.0"


def main() -> None:
    import importlib

    _mod = importlib.import_module(".main", package=__package__)
    _mod.main()
