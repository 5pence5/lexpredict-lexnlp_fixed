.. _nlp_en_segments_sentences:

=====================================================================
:mod:`lexnlp.nlp.en.segments.sentences`: Segmenting sentences in text
=====================================================================

The :mod:`lexnlp.nlp.en.segments.sentences` module contains methods for segmenting text
into zero or more sentences.

NUPunkt decides which full stops end a sentence. LexNLP's own rules read the layout: a blank line or a
table row ends a sentence, and a clause number stays with the heading or sentence that follows it ::

    >>> from lexnlp.nlp.en.segments.sentences import get_sentence_list, get_sentence_span_list
    >>> print(get_sentence_list("The case is reported at 347 F.3d 672 (9th Cir. 2003). Acme Corp. appealed."))
    ['The case is reported at 347 F.3d 672 (9th Cir. 2003).', 'Acme Corp. appealed.']
    >>> print(get_sentence_span_list("Buyer pays. Seller ships."))
    [(0, 11, 'Buyer pays.'), (12, 25, 'Seller ships.')]

.. attention::
    The sections below are a work in progress.  Thank you for your patience
    while we continue to expand and improve our documentation coverage.

    If you have any questions in the meantime, please feel free to log issues on
    GitHub at the URL below or contact us at the email below:

    - GitHub issues: https://github.com/LexPredict/lexpredict-lexnlp
    - Email: support@contraxsuite.com

.. automodule:: lexnlp.nlp.en.segments.sentences
    :members:
