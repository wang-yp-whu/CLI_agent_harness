"""Lexical retrieval over saved workspace sessions."""

import re
from collections.abc import Callable
from pathlib import Path
from stat import S_ISREG

from .context import RetrievedReference
from .session import UserMessage
from .session_persistence import SessionPersistenceError, load_session


MAX_REFERENCES = 3
MAX_EXCERPT_CHARS = 400
MAX_SESSION_BYTES = 1_048_576
_HAN = "\u3400-\u9fff"
_TERM_RUNS = re.compile(fr"[{_HAN}]+|[^\W_{_HAN}]+")


def lexical_terms(text: str) -> set[str]:
    terms = set()
    for run in _TERM_RUNS.findall(text.casefold()):
        if "\u3400" <= run[0] <= "\u9fff" and len(run) > 1:
            terms.update(run[index:index + 2] for index in range(len(run) - 1))
        else:
            terms.add(run)
    return terms


def retrieve_references(
    session_dir: Path, prompt: str, *, current_session: str | None = None, allow_local: bool = False,
    on_local_reference: Callable[[], None] | None = None,
) -> tuple[RetrievedReference, ...]:
    """Find excerpts from other sessions by counting shared Chinese bigrams or words."""
    query_terms = lexical_terms(prompt)
    if not query_terms:
        return ()
    current = Path(current_session).expanduser().resolve() if current_session is not None else None
    current_stat = None
    if current is not None:
        try:
            current_stat = current.stat()
        except FileNotFoundError:
            pass

    hits: list[tuple[int, RetrievedReference, bool]] = []
    for folder, subdirs, filenames in session_dir.walk(follow_symlinks=False):
        subdirs.sort()
        for name in sorted(filenames):
            path = folder / name
            if path.suffix.casefold() != ".json" or path == current:
                continue
            try:
                file_stat = path.stat(follow_symlinks=False)
                if not S_ISREG(file_stat.st_mode):
                    continue
                if current_stat is not None and (file_stat.st_dev, file_stat.st_ino) == (
                    current_stat.st_dev, current_stat.st_ino,
                ):
                    continue
                session = load_session(path, max_bytes=MAX_SESSION_BYTES)
            except (OSError, SessionPersistenceError, RecursionError):
                continue

            if session.local_only and not allow_local:
                continue
            source = path.relative_to(session_dir).as_posix()
            best_score, best_excerpt = 0, ""
            for message in reversed(session.messages):
                if not isinstance(message, UserMessage):
                    continue
                text = message.content.strip()
                excerpt = text if len(text) <= MAX_EXCERPT_CHARS else text[:MAX_EXCERPT_CHARS - 1] + "…"
                score = len(query_terms & lexical_terms(excerpt))
                if score > best_score:
                    best_score, best_excerpt = score, excerpt
            if best_score:
                # Persisted JSON can contain escaped lone surrogates. Keep context UTF-8 encodable.
                try:
                    source.encode("utf-8")
                    best_excerpt.encode("utf-8")
                except UnicodeEncodeError:
                    continue
                hits.append((best_score, RetrievedReference(source, best_excerpt), session.local_only))

    hits.sort(key=lambda hit: (-hit[0], hit[1].source))
    selected = hits[:MAX_REFERENCES]
    if on_local_reference is not None and any(private for _, _, private in selected):
        on_local_reference()
    return tuple(reference for _, reference, _ in selected)
