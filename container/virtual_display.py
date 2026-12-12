"""Start the Workspace's virtual display, so a Task's graphical program has a screen to open its windows on."""

from os import environ as os_environ
from shutil import which as shutil_which
from socket import AF_UNIX, SOCK_STREAM, socket as socket_socket
from subprocess import DEVNULL, Popen as subprocess_Popen
from sys import stderr as sys_stderr
from time import monotonic as time_monotonic, sleep as time_sleep

DISPLAY_SERVER = "Xvfb"
DISPLAY_NAME = ":99"
# One screen, large enough for a desktop program's window, with 24-bit colour.
SCREEN = "1280x800x24"
SOCKET_PATH = "/tmp/.X11-unix/X99"
READY_SECONDS = 10.0
READY_POLL_SECONDS = 0.1


def display_answers() -> bool:
    """Whether the display server accepts a connection on its socket, a file or, on Linux, the abstract name of that path."""
    for address in (SOCKET_PATH, "\0" + SOCKET_PATH):
        with socket_socket(AF_UNIX, SOCK_STREAM) as probe:
            try:
                probe.connect(address)
            except OSError:
                continue
            return True
    return False


def start_virtual_display() -> bool:
    """Start the virtual display server and name it in the environment every tool process inherits; return whether it runs.

    The server listens on its local socket only and never on the network, and it runs as the account that started it, so
    the entrypoint starts it after the privilege drop and a Task's program has no more reach through it than through
    any other process of the sandbox. A Workspace image without the server, or a display that does not come up, leaves
    the environment as it was and the Workspace serves as before, a graphical program failing with its own display error.
    """
    program = shutil_which(DISPLAY_SERVER)
    if not program:
        return False
    if display_answers():
        os_environ["DISPLAY"] = DISPLAY_NAME
        return True
    try:
        server = subprocess_Popen(
            [program, DISPLAY_NAME, "-screen", "0", SCREEN, "-nolisten", "tcp", "-noreset"],
            stdin=DEVNULL,
            stdout=DEVNULL,
            stderr=DEVNULL,
            start_new_session=True,
        )
    except OSError as err:
        print(f"Workspace virtual display not started: {err}", file=sys_stderr)
        return False
    deadline = time_monotonic() + READY_SECONDS
    while time_monotonic() < deadline:
        if server.poll() is not None:
            print(f"Workspace virtual display ended at start with status {server.returncode}", file=sys_stderr)
            return False
        if display_answers():
            os_environ["DISPLAY"] = DISPLAY_NAME
            return True
        time_sleep(READY_POLL_SECONDS)
    print(f"Workspace virtual display not ready in {READY_SECONDS:g} seconds", file=sys_stderr)
    server.kill()
    server.wait()
    return False
