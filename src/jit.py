"""Optional Numba. Falls back to plain Python so the package runs anywhere."""
try:  # pragma: no cover
    from numba import njit  # type: ignore
    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f
