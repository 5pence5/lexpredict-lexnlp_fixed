from protocol import serve


def build(capability, language):
    if capability not in ("citation", "law") or language != "en":
        raise NotImplementedError
    from eyecite import get_citations
    from eyecite.models import FullCaseCitation, FullLawCitation

    wanted = FullCaseCitation if capability == "citation" else FullLawCitation
    return lambda text: ((*c.span(), None) for c in get_citations(text) if isinstance(c, wanted))


if __name__ == "__main__":
    serve(build)
