"""File names from stored image paths.

artifacts/image_paths.json was written on Windows, so its entries look like
C:\\Users\\...\\data\\images\\00000.jpg. On Linux (the Vercel container),
pathlib.Path treats backslashes as ordinary characters, so Path(p).name returns
the whole string instead of 00000.jpg and every image URL breaks.
PureWindowsPath accepts both \\ and / as separators, so it gives the bare
file name on any operating system.
"""

from pathlib import PureWindowsPath


def image_name(path: str) -> str:
    """Return the bare file name, for example 00000.jpg, from a Windows or POSIX path."""
    return PureWindowsPath(str(path)).name
