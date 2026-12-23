import re

from protocol import locate, serve


def paragraphs(text):
    start = 0
    for gap in re.finditer(r"\n\s*\n", text):
        yield start, text[start : gap.start()]
        start = gap.end()
    yield start, text[start:]


def build(capability, language):
    if capability != "sentence" or language not in ("en", "de", "es"):
        raise NotImplementedError
    import pysbd

    splitter = pysbd.Segmenter(language=language, clean=False)

    # pySBD slows down sharply on long texts, so give it a paragraph at a time.
    def extract(text):
        for offset, part in paragraphs(text):
            for start, end, _ in locate(part, splitter.segment(part)) if part.strip() else ():
                yield offset + start, offset + end, None

    return extract


if __name__ == "__main__":
    serve(build)
