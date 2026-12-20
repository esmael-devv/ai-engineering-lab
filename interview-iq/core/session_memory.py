from copy import deepcopy
from uuid import uuid4


class SessionMemory:
    def __init__(self):
        self.session_id = str(uuid4())
        self._history = []

    def add(self, evaluation: dict) -> None:
        self._history.append(deepcopy(evaluation))

    def get_history(self) -> list[dict]:
        return deepcopy(self._history)

    def count(self) -> int:
        return len(self._history)

    def clear(self) -> None:
        self._history.clear()
