"""Ask a model about a document, and return only what its quotes bear out."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any, Final, Literal

from lexnext.ai import prompts
from lexnext.ai.errors import ContextOverflowError, ModelError
from lexnext.ai.evidence import Checker, Problem, Proof, Verified, says_absent
from lexnext.ai.fields import Field, FieldValue, check_fields
from lexnext.ai.models import Model, Reply, Request, check_allowed, estimate_tokens
from lexnext.ai.prompts import Claim, Item
from lexnext.ai.quotes import merge_spans
from lexnext.ai.reading import Mask, Window, make_windows, most_relevant, split_passages
from lexnext.ai.results import (
    Answer,
    Call,
    FieldResult,
    Filled,
    Found,
    Statement,
    Status,
    Support,
)
from lexnext.core.document import Document
from lexnext.core.model import Issue, Span

type SecondLook = Literal["auto", "always", "never"]
type HowMuch = Literal["all", "relevant"]

_ANSWER_TOKENS: Final = 1500
_TASK_RESERVE: Final = 1200
_SMALLEST_WINDOW: Final = 400
_LARGEST_WINDOW: Final = 100_000

_MESSAGES: Final[Mapping[str, str]] = {
    "not_in_text": "a quote was not in the document word for word",
    "cuts_a_word": "a quote began or ended inside a word or figure",
    "too_short": "a quote was too short to prove anything",
    "no_quote": "something was said without a quote",
    "value_not_in_quote": "a value was not stated in its quote",
    "bad_value": "a value did not have the form asked for",
    "figure_not_in_quote": "a statement had a figure that is not in its quotes",
    "bad_reply": "the model's reply could not be read",
    "cut_off": "the model's reply was cut off",
    "not_supported": "the quotes do not say what the answer said",
    "retracted": "a first answer failed the checks, and the model then found nothing",
    "said_absent": "the model said the document is silent, which no quote can prove",
    "part_not_read": "part of the document could not be read by the model",
    "read_in_part": "only the most relevant part of the document was read",
    "not_combined": "answers from different parts are listed side by side, not combined",
    "refused": "the model declined to answer",
    "second_look_failed": "the check of quotes against the answer could not be made",
}


def _issue(code: str) -> Issue:
    return Issue(code, _MESSAGES.get(code, "the model could not be used"))


@dataclass(frozen=True, slots=True)
class _Outcome[T]:
    """What came out of one window."""

    window: Window
    good: tuple[Verified[T], ...] = ()
    problems: tuple[Problem, ...] = ()
    notes: tuple[str, ...] = ()
    failure: str | None = None


type _Read = Callable[[str], Any]


@dataclass(slots=True)
class _Session:
    """Everything about one document while it is being asked about."""

    document: Document
    checker: Checker
    windows: tuple[Window, ...]
    complete: bool
    budget: int
    seal: str
    calls: list[Call] = field(default_factory=list)


class Asker:
    """Asks one model about documents, with fixed settings.

    Args:
        model: The model to use. There is no default.
        mask: Names to hide from the model, see :class:`Mask`.
        read: ``all`` reads the whole document, in several requests if it is long.
            ``relevant`` reads only the passages that share most words with the
            question, in one request. Then "not found" proves little, and the
            result says so.
        second_look: Whether a model checks in a second request that the quotes
            say what the answer says. ``auto`` does this for everything that code
            cannot check: open answers, yes-or-no and choices.
        judge: The model for the second look. The same model when not given.
        correct: How often the model may try again after failing the checks.
        window_tokens: The most document text in one request.
        fields_at_once: How many fields go into one request.
        max_requests: Raise before sending anything if reading would take more
            requests than this.
        workers: How many questions, or groups of fields, are handled at once.
    """

    def __init__(
        self,
        model: Model,
        *,
        mask: Mask | Mapping[str, str] | Iterable[str] = (),
        read: HowMuch = "all",
        second_look: SecondLook = "auto",
        judge: Model | None = None,
        correct: int = 1,
        window_tokens: int | None = None,
        fields_at_once: int = 6,
        max_requests: int | None = None,
        workers: int = 1,
    ) -> None:
        if read not in ("all", "relevant"):
            raise ValueError("read is 'all' or 'relevant'")
        if second_look not in ("auto", "always", "never"):
            raise ValueError("second_look is 'auto', 'always' or 'never'")
        if correct < 0 or fields_at_once < 1 or workers < 1:
            raise ValueError("correct must be 0 or more, fields_at_once and workers 1 or more")
        self.model: Final = model
        self.judge: Final = judge or model
        self.mask: Final = mask if isinstance(mask, Mask) else Mask(mask)
        self.read: Final = read
        self.second_look: Final = second_look
        self.correct: Final = correct
        self.fields_at_once: Final = fields_at_once
        self.max_requests: Final = max_requests
        self.workers: Final = workers
        room = (
            model.context_tokens - estimate_tokens(prompts.SYSTEM) - _TASK_RESERVE - _ANSWER_TOKENS
        )
        self._budget: Final = min(room, window_tokens or _LARGEST_WINDOW)
        if self._budget < _SMALLEST_WINDOW:
            raise ValueError("the model's context is too small; about 5,000 tokens is the least")

    # What callers use

    def ask(self, document: str | Document, question: str) -> Answer:
        """Answer one open question."""
        return self.ask_many(document, [question])[0]

    def ask_many(self, document: str | Document, questions: Iterable[str]) -> tuple[Answer, ...]:
        """Answer several questions about one document."""
        asked = tuple(questions)
        for question in asked:
            if not isinstance(question, str) or not question.strip():
                raise ValueError("a question must be text and not blank")
        document = _document(document)
        sessions = [self._open(document, question) for question in asked]
        self._check_plan(sessions)
        return self._each(self._answer, list(zip(sessions, asked, strict=True)))

    def fill(self, document: str | Document, fields: Iterable[Field]) -> Filled:
        """Find the value of each field."""
        wanted = check_fields(tuple(fields))
        document = _document(document)
        groups = self._groups(wanted)
        sessions = [self._open(document, _query(group)) for group in groups]
        self._check_plan(sessions)
        parts = self._each(self._fill_group, list(zip(sessions, groups, strict=True)))
        return Filled(
            results=tuple(result for part in parts for result in part),
            calls=tuple(call for session in sessions for call in session.calls),
            document_sha256=document.sha256,
            prompt_version=prompts.PROMPT_VERSION,
        )

    def preview(
        self, document: str | Document, questions: Iterable[str] = (), fields: Iterable[Field] = ()
    ) -> tuple[Request, ...]:
        """Return the first requests exactly as they would be sent, without sending them.

        Later requests, for corrections and the second look, hold only text that
        is already in these.
        """
        document = _document(document)
        requests = []
        for question in questions:
            session = self._open(document, question)
            task = prompts.answer_task(self.mask.hide(question))
            requests += [
                self._request(session, w, task, prompts.ANSWER_SCHEMA) for w in session.windows
            ]
        wanted = tuple(fields)
        for group in self._groups(check_fields(wanted)) if wanted else ():
            session = self._open(document, _query(group))
            task = prompts.fields_task(group, self.mask.hide)
            schema = prompts.fields_schema(group)
            requests += [self._request(session, w, task, schema) for w in session.windows]
        for request in requests:
            self.mask.check(request.system, request.document, request.task, repr(request.schema))
        return tuple(requests)

    # Set-up

    def _groups(self, fields: tuple[Field, ...]) -> list[tuple[Field, ...]]:
        size = self.fields_at_once
        return [fields[i : i + size] for i in range(0, len(fields), size)]

    def _each[A, B, R](
        self, work: Callable[[A, B], R], items: Sequence[tuple[A, B]]
    ) -> tuple[R, ...]:
        if self.workers == 1 or len(items) < 2:
            return tuple(work(a, b) for a, b in items)
        with ThreadPoolExecutor(self.workers) as pool:
            futures = [pool.submit(work, a, b) for a, b in items]
            try:
                return tuple(future.result() for future in futures)
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise

    def _open(self, document: Document, query: str) -> _Session:
        view = self.mask.view(document)
        text = view.text
        passages = split_passages(text)
        shown = passages
        if self.read == "relevant":
            shown = most_relevant(text, passages, self.mask.hide(query), self._budget)
        windows = make_windows(text, shown, self._budget)
        seal = document.sha256[:12]
        while seal in text:
            seal += "x"
        return _Session(
            document=document,
            checker=Checker(view, self.mask),
            windows=windows,
            complete=len(shown) == len(passages),
            budget=self._budget,
            seal=seal,
        )

    def _check_plan(self, sessions: Sequence[_Session]) -> None:
        planned = sum(len(session.windows) for session in sessions)
        if self.max_requests is not None and planned > self.max_requests:
            raise ValueError(
                f"reading this takes at least {planned} requests, more than max_requests"
            )

    # Talking to the model

    def _request(
        self, session: _Session, window: Window, task: str, schema: Mapping[str, Any]
    ) -> Request:
        shown = prompts.show(session.checker.view.text, window, session.seal)
        return Request(prompts.SYSTEM, shown, task, schema, _ANSWER_TOKENS)

    def _send(
        self,
        session: _Session,
        model: Model,
        request: Request,
        purpose: Literal["read", "correct", "combine", "judge"],
    ) -> Reply:
        """Send a request. This is the only place where text goes to a model."""
        destination = model.destination
        check_allowed(destination, model.allow_send_to)
        self.mask.check(request.system, request.document, request.task, repr(request.schema))
        started = time.monotonic()
        error: str | None = None
        reply: Reply | None = None
        try:
            reply = model.generate(request)
        except ModelError as problem:
            error = problem.code
            raise
        finally:
            session.calls.append(
                Call(
                    purpose=purpose,
                    model=reply.model if reply else model.name,
                    host=destination.host,
                    left_this_machine=not destination.on_this_machine,
                    characters=request.characters,
                    request_sha256=request.fingerprint,
                    seconds=round(time.monotonic() - started, 3),
                    input_tokens=reply.input_tokens if reply else None,
                    output_tokens=reply.output_tokens if reply else None,
                    error=error,
                )
            )
        return reply

    def _read_window[T](
        self,
        session: _Session,
        window: Window,
        task: str,
        schema: Mapping[str, Any],
        examine: Callable[[str, Window], _Outcome[T]],
        purpose: Literal["read", "combine"] = "read",
    ) -> list[_Outcome[T]]:
        """Read one window. Splits it when it turns out too long for the model."""
        note = ""
        first: _Outcome[T] | None = None
        outcome = _Outcome[T](window)
        for attempt in range(self.correct + 1):
            request = self._request(session, window, task + note, schema)
            try:
                reply = self._send(session, self.model, request, "correct" if attempt else purpose)
            except ContextOverflowError as error:
                halves = window.halves()
                if halves is None:
                    return [_Outcome(window, failure=error.code)]
                return [
                    part
                    for half in halves
                    for part in self._read_window(session, half, task, schema, examine, purpose)
                ]
            except ModelError as error:
                if error.fatal:
                    raise
                # A failed second try must not hide what was wrong with the first.
                return [first or _Outcome(window, failure=error.code)]
            if reply.finish == "refusal":
                return [first or _Outcome(window, failure="refused")]
            if reply.finish == "length":
                outcome = _Outcome(window, problems=(Problem("cut_off"),))
            else:
                try:
                    outcome = examine(reply.text, window)
                except ValueError:
                    outcome = _Outcome(window, problems=(Problem("bad_reply"),))
            if not outcome.problems:
                if first is not None and not outcome.good:
                    return [replace(outcome, notes=(*outcome.notes, "retracted"))]
                return [outcome]
            first = first or outcome
            told = dict.fromkeys(problem.tell() for problem in outcome.problems[:8])
            note = prompts.correction(list(told))
        return [outcome]

    # Open questions

    def _answer(self, session: _Session, question: str) -> Answer:
        hidden = self.mask.hide(question)
        task = prompts.answer_task(hidden)

        def examine(text: str, window: Window) -> _Outcome[Statement]:
            good, problems, notes = [], [], []
            for item in prompts.read_answer(text):
                if says_absent(str(item.content)):
                    notes.append("said_absent")
                    continue
                checked = session.checker.statement(item, window.spans, hidden)
                if isinstance(checked, Verified):
                    good.append(checked)
                else:
                    problems += checked
            return _Outcome(window, tuple(good), tuple(problems), tuple(notes))

        outcomes = [
            outcome
            for window in session.windows
            for outcome in self._read_window(session, window, task, prompts.ANSWER_SCHEMA, examine)
        ]
        # A part with a failed check gives nothing at all, not the half that passed.
        answers = [o.good for o in outcomes if o.good and not o.problems]
        codes = _codes(outcomes)
        statements = _once(statement for good in answers for statement in good)
        if len(answers) > 1:
            combined = self._combine(session, statements, task, prompts.ANSWER_SCHEMA, examine)
            if combined:
                statements = combined
            else:
                codes.append("not_combined")
        verdicts = self._judge(
            session,
            [
                None
                if self.second_look == "never"
                else self._claim(session, hidden, s.said, s.proofs)
                for s in statements
            ],
            codes,
        )
        kept: tuple[Statement, ...] = ()
        if verdicts is not None:
            kept = tuple(
                replace(s.result, support=v or s.result.support)
                for s, v in zip(statements, verdicts, strict=True)
            )
        else:
            codes.append("not_supported")
        read, read_all = _coverage(session, outcomes)
        status = _status(outcomes, bool(kept), bool(statements) and not kept, read_all)
        if self.read == "relevant" and not session.complete:
            codes.append("read_in_part")
        return Answer(
            question=question,
            status=status,
            statements=kept,
            read=read,
            read_all=read_all,
            issues=tuple(_issue(code) for code in dict.fromkeys(codes)),
            calls=tuple(session.calls),
            document_sha256=session.document.sha256,
            prompt_version=prompts.PROMPT_VERSION,
        )

    def _combine[T](
        self,
        session: _Session,
        found: Sequence[Verified[T]],
        task: str,
        schema: Mapping[str, Any],
        examine: Callable[[str, Window], _Outcome[T]],
    ) -> tuple[Verified[T], ...]:
        """Ask again, showing only the passages around the quotes. Empty if that fails."""
        text = session.checker.view.text
        spans = merge_spans(proof.sentence for item in found for proof in item.proofs)
        passages = tuple(
            p for p in split_passages(text) if any(p.span.overlaps(span) for span in spans)
        )
        windows = make_windows(text, passages, session.budget)
        if len(windows) != 1:
            return ()
        outcomes = self._read_window(session, windows[0], task, schema, examine, "combine")
        if len(outcomes) != 1 or outcomes[0].problems or outcomes[0].failure:
            return ()
        return outcomes[0].good

    # The second look

    def _claim(self, session: _Session, asked: str, said: str, proofs: Sequence[Proof]) -> Claim:
        text = session.checker.view.text
        # The judge sees whole sentences, so that nothing left out can hide from it.
        spans = merge_spans(proof.sentence for proof in proofs)
        return Claim(asked, said, tuple(text[s.start : s.end] for s in spans))

    def _judge(
        self, session: _Session, claims: Sequence[Claim | None], codes: list[str]
    ) -> tuple[Support | None, ...] | None:
        """Return the support of each claim, or ``None`` if any claim is not supported."""
        verdicts = self._verdicts(session, [c for c in claims if c is not None], codes)
        if any(v not in ("yes", "unchecked") for v in verdicts):
            return None
        remaining = iter(verdicts)
        return tuple(
            None if claim is None else ("judged" if next(remaining) == "yes" else "unchecked")
            for claim in claims
        )

    def _verdicts(
        self, session: _Session, claims: Sequence[Claim], codes: list[str]
    ) -> tuple[str, ...]:
        if not claims:
            return ()
        request = Request(
            prompts.JUDGE,
            prompts.judge_document(claims, session.seal),
            prompts.judge_task(len(claims)),
            prompts.JUDGE_SCHEMA,
            _ANSWER_TOKENS,
        )
        for _ in range(2):
            try:
                reply = self._send(session, self.judge, request, "judge")
                if reply.finish == "done":
                    return prompts.read_verdicts(reply.text, len(claims))
            except ModelError as error:
                if error.fatal:
                    raise
                if len(claims) > 1:
                    break
            except ValueError:
                pass
            if len(claims) > 1:
                break
        if len(claims) > 1:
            # Too much at once. Ask about each by itself.
            return tuple(v for claim in claims for v in self._verdicts(session, [claim], codes))
        codes.append("second_look_failed")
        return ("unchecked",)

    # Fields

    def _fill_group(self, session: _Session, group: tuple[Field, ...]) -> tuple[FieldResult, ...]:
        by_field: dict[str, list[_Outcome[Found]]] = {f.name: [] for f in group}
        for window in session.windows:
            for name, outcomes in self._read_fields(session, window, group).items():
                by_field[name] += outcomes
        return tuple(self._settle(session, f, by_field[f.name]) for f in group)

    def _read_fields(
        self, session: _Session, window: Window, group: tuple[Field, ...]
    ) -> dict[str, list[_Outcome[Found]]]:
        """Read all fields at once, then ask again only about those that went wrong."""
        task = prompts.fields_task(group, self.mask.hide)
        schema = prompts.fields_schema(group)
        done: dict[str, list[_Outcome[Found]]] = {f.name: [] for f in group}
        request = self._request(session, window, task, schema)
        broken: str | None = None
        try:
            reply = self._send(session, self.model, request, "read")
            if reply.finish == "refusal":
                return {name: [_Outcome(window, failure="refused")] for name in done}
            if reply.finish == "length":
                broken = "cut_off"
            else:
                items = prompts.read_fields(reply.text, group)
        except ContextOverflowError as error:
            halves = window.halves()
            if halves is None:
                return {name: [_Outcome(window, failure=error.code)] for name in done}
            for half in halves:
                for name, outcomes in self._read_fields(session, half, group).items():
                    done[name] += outcomes
            return done
        except ModelError as error:
            if error.fatal:
                raise
            return {name: [_Outcome(window, failure=error.code)] for name in done}
        except ValueError:
            broken = "bad_reply"
        if broken and len(group) > 1:
            # Too much for the model at once.
            middle = len(group) // 2
            return {
                **self._read_fields(session, window, group[:middle]),
                **self._read_fields(session, window, group[middle:]),
            }
        for wanted in group:
            outcome = (
                _Outcome[Found](window, problems=(Problem(broken),))
                if broken
                else self._examine(session, wanted, items[wanted.name], window)
            )
            if outcome.problems and self.correct:
                done[wanted.name] += self._correct_field(session, wanted, outcome)
            else:
                done[wanted.name].append(outcome)
        return done

    def _examine(
        self, session: _Session, wanted: Field, items: Iterable[Item], window: Window
    ) -> _Outcome[Found]:
        good, problems = [], []
        for item in items:
            checked = session.checker.value(wanted, item, window.spans)
            if isinstance(checked, Verified):
                good.append(checked)
            else:
                problems += checked
        return _Outcome(window, tuple(good), tuple(problems))

    def _correct_field(
        self, session: _Session, wanted: Field, first: _Outcome[Found]
    ) -> list[_Outcome[Found]]:
        def examine(text: str, window: Window) -> _Outcome[Found]:
            items = prompts.read_fields(text, [wanted])[wanted.name]
            return self._examine(session, wanted, items, window)

        told = dict.fromkeys(problem.tell() for problem in first.problems[:8])
        task = prompts.fields_task([wanted], self.mask.hide) + prompts.correction(list(told))
        request = self._request(session, first.window, task, prompts.fields_schema([wanted]))
        for _ in range(self.correct):
            try:
                reply = self._send(session, self.model, request, "correct")
                if reply.finish != "done":
                    continue
                outcome = examine(reply.text, first.window)
            except ModelError as error:
                if error.fatal:
                    raise
                return [first]
            except ValueError:
                continue
            if not outcome.problems:
                return [outcome if outcome.good else replace(outcome, notes=("retracted",))]
            told = dict.fromkeys(problem.tell() for problem in outcome.problems[:8])
            task = prompts.fields_task([wanted], self.mask.hide) + prompts.correction(list(told))
            request = replace(request, task=task)
            first = outcome
        return [first]

    def _settle(
        self, session: _Session, wanted: Field, outcomes: Sequence[_Outcome[Found]]
    ) -> FieldResult:
        """Bring together what the windows gave for one field."""
        codes = _codes(outcomes)
        # Each value stands by itself, so good ones are kept next to refused ones.
        found = _same_values(v for o in outcomes for v in o.good)
        others: tuple[Verified[Found], ...] = ()
        if len(found) > 1 and not wanted.many:
            chosen = self._choose(session, wanted, found)
            others = tuple(v for v in found if not chosen or v.result.value != chosen.result.value)
            found = (chosen,) if chosen else ()
        judged: list[Verified[Found]] = []
        for item in found:
            look = self.second_look == "always" or (
                self.second_look == "auto" and item.result.support == "unchecked"
            )
            asked = self.mask.hide(wanted.description)
            claim = self._claim(session, asked, item.said, item.proofs) if look else None
            verdict = self._judge(session, [claim], codes)
            if verdict is None:
                codes.append("not_supported")
                continue
            support = verdict[0] if item.result.support == "unchecked" else None
            judged.append(
                replace(item, result=replace(item.result, support=support or item.result.support))
            )
        read, read_all = _coverage(session, outcomes)
        refused = bool(found) and not judged
        status = _status(outcomes, bool(judged), refused, read_all)
        if others and not found:
            status = "conflict"
        if self.read == "relevant" and not session.complete:
            codes.append("read_in_part")
        return FieldResult(
            name=wanted.name,
            status=status,
            found=tuple(v.result for v in judged),
            alternatives=tuple(v.result for v in others),
            read=read,
            read_all=read_all,
            issues=tuple(_issue(code) for code in dict.fromkeys(codes)),
        )

    def _choose(
        self, session: _Session, wanted: Field, found: Sequence[Verified[Found]]
    ) -> Verified[Found] | None:
        """Let the model pick between different values, seeing them side by side."""

        def examine(text: str, window: Window) -> _Outcome[Found]:
            items = prompts.read_fields(text, [wanted])[wanted.name]
            return self._examine(session, wanted, items, window)

        task = prompts.fields_task([wanted], self.mask.hide)
        schema = prompts.fields_schema([wanted])
        chosen = _same_values(self._combine(session, found, task, schema, examine))
        return chosen[0] if len(chosen) == 1 else None


# Helpers


def _document(document: str | Document) -> Document:
    return document if isinstance(document, Document) else Document(document)


def _query(fields: Iterable[Field]) -> str:
    return " ".join(f"{f.name.replace('_', ' ')} {f.description}" for f in fields)


def _once[T](items: Iterable[Verified[T]]) -> tuple[Verified[T], ...]:
    """Drop repeats that come from the passage two windows share."""
    kept: dict[tuple[Span, ...], Verified[T]] = {}
    for item in items:
        kept.setdefault(tuple(sorted(p.quote.span for p in item.proofs)), item)
    return tuple(kept.values())


def _same_values(items: Iterable[Verified[Found]]) -> tuple[Verified[Found], ...]:
    """Merge results with the same value and keep all of their quotes."""
    kept: dict[tuple[type, FieldValue], Verified[Found]] = {}
    for item in items:
        value = item.result.value
        key = (type(value), " ".join(value.split()) if isinstance(value, str) else value)
        old = kept.get(key)
        if old is None:
            kept[key] = item
            continue
        new = [p for p in item.proofs if p.quote not in old.result.quotes]
        quotes = (*old.result.quotes, *(p.quote for p in new))
        kept[key] = replace(
            old, result=replace(old.result, quotes=quotes), proofs=(*old.proofs, *new)
        )
    return tuple(kept.values())


def _codes[T](outcomes: Iterable[_Outcome[T]]) -> list[str]:
    codes = []
    for outcome in outcomes:
        codes += [problem.code for problem in outcome.problems]
        codes += outcome.notes
        if outcome.failure:
            codes += [outcome.failure, "part_not_read"]
    return codes


def _coverage[T](
    session: _Session, outcomes: Sequence[_Outcome[T]]
) -> tuple[tuple[Span, ...], bool]:
    """Return what was read, in source positions, and whether it was everything."""
    view = session.checker.view
    shown = merge_spans(s for o in outcomes if not o.failure for s in o.window.spans)
    complete = session.complete and not any(o.failure for o in outcomes)
    return tuple(view.to_source(s.start, s.end) for s in shown), complete


def _status[T](
    outcomes: Sequence[_Outcome[T]], answered: bool, refused: bool, read_all: bool
) -> Status:
    if answered:
        return "answered"
    if refused or any(o.problems for o in outcomes):
        return "withheld"
    if outcomes and all(o.failure for o in outcomes):
        return "failed"
    return "not_found" if read_all else "not_found_in_part_read"


# Shortcuts


def ask(document: str | Document, question: str, *, model: Model, **options: Any) -> Answer:
    """Answer one question about a document. Options are those of :class:`Asker`."""
    return Asker(model, **options).ask(document, question)


def ask_many(
    document: str | Document, questions: Iterable[str], *, model: Model, **options: Any
) -> tuple[Answer, ...]:
    """Answer several questions about a document. Options are those of :class:`Asker`."""
    return Asker(model, **options).ask_many(document, questions)


def fill(
    document: str | Document, fields: Iterable[Field], *, model: Model, **options: Any
) -> Filled:
    """Find the value of each field in a document. Options are those of :class:`Asker`."""
    return Asker(model, **options).fill(document, fields)
