def is_interactive() -> bool:
    """Return True when running in an interactive session (IPython, VS Code cells, Jupyter)."""
    try:
        __IPYTHON__
        return True
    except NameError:
        return False
