from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class NoteEvent:
    tick: int
    instrument: str
    key: int
