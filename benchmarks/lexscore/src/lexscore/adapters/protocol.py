"""What every adapter needs: read a text, answer with spans.

This file runs inside the tool's own Python, so it uses only the standard
library and no other part of lexscore.
"""

import inspect
import json
import os
import sys
import time


def serve(build):
    """``build(capability, language)`` returns a function from text to (start, end, value) items.

    A fourth part, from 0 to 1, says how sure the tool is. Leave it out when the tool gives no measured confidence.
    The function may take a ``region`` as well, the country of the document or None.
    ``build`` should raise ``NotImplementedError`` for anything the tool does not do.
    """
    # Tools may print. Keep the real output for answers and send the rest to stderr.
    answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    def say(message):
        answers.write(json.dumps(message) + "\n")
        answers.flush()

    capability, language = sys.argv[1:3]
    try:
        extract = build(capability, language)
    except NotImplementedError:
        say({"error": f"this tool does not do {capability} in {language}"})
        return
    takes_region = "region" in inspect.signature(extract).parameters
    say({"ready": True})
    for line in sys.stdin:
        message = json.loads(line)
        options = {"region": message.get("region")} if takes_region else {}
        started = time.perf_counter()
        try:
            spans = [
                [int(s), int(e), None if v is None else str(v), *sure]
                for s, e, v, *sure in extract(message["text"], **options)
            ]
            say({"spans": spans, "seconds": time.perf_counter() - started})
        except Exception as error:
            say({"error": repr(error)[:300], "seconds": time.perf_counter() - started})


def locate(text, pieces):
    """Find each piece in order, for tools that return strings without positions."""
    cursor = 0
    for piece in pieces:
        piece = piece.strip()
        start = text.find(piece, cursor) if piece else -1
        if start >= 0:
            cursor = start + len(piece)
            yield start, cursor, None
