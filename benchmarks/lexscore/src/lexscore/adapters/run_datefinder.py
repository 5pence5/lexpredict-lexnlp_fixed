import datetime

from protocol import serve


def build(capability, language):
    if capability != "date" or language != "en":
        raise NotImplementedError
    import datefinder

    # A fixed base date, so a missing day or month is filled in the same way every time.
    base = datetime.datetime(2000, 1, 1)

    def extract(text):
        # datefinder 1.0 counts positions in UTF-8 bytes, not characters.
        encoded = text.encode()
        for date, span in datefinder.find_dates(text, index=True, base_date=base):
            start, end = (len(encoded[:place].decode(errors="ignore")) for place in span)
            yield start, end, date.date().isoformat()

    return extract


if __name__ == "__main__":
    serve(build)
