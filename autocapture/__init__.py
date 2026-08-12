# Tiny build-free Streamlit custom component that opens the webcam and
# auto-captures ONE photo once the camera is actually streaming (2-second
# countdown), then hands the JPEG back to Python as a base64 data URL.
#
# No npm / React build needed: Streamlit serves index.html straight from
# this folder. The component talks to Python through the standard
# "vanilla component" postMessage protocol (see index.html).
import os

import streamlit.components.v1 as components

_PARENT_DIR = os.path.dirname(os.path.abspath(__file__))

_auto_capture = components.declare_component(
    "auto_capture",
    path=_PARENT_DIR,
)


def auto_capture(capture_round=0, height=320, key=None):
    """Render the auto-capture webcam component.

    Returns
    -------
    str | None
        - a ``"data:image/jpeg;base64,..."`` string once a photo was taken,
        - ``"__CAMERA_ERROR__:<message>"`` when the camera can't start, or
        - ``None`` while the camera is still starting / no capture yet.

    Parameters
    ----------
    capture_round : int
        Bump this to make the component re-open the camera and capture a
        fresh photo (used for retries and for checking out after checking in).
    height : int
        Initial iframe height in pixels; the component adjusts it to match
        the live video once it starts streaming.
    key : str
        Unique widget key. Use a fresh key per capture round so Python
        never re-reads an old photo on a later rerun.
    """
    return _auto_capture(
        capture_round=capture_round,
        height=height,
        key=key,
        default=None,
    )
