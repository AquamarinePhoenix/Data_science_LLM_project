from pathlib import Path
from datetime import datetime

project_root = Path(__file__).resolve().parent.parent

log_file = project_root / "log" / "log.txt"
history_file = project_root / "log" / "log#his.txt"

log_file.touch(exist_ok=True)
history_file.touch(exist_ok=True)

def write_to_log(text: str) -> None:
    timestamp = datetime.now().isoformat(sep=" ", timespec="seconds")
    message = f"({timestamp}) {text}"

    print(f"{message}\n")

    with log_file.open("a", encoding="utf-8") as file:
        file.write(f"{message}\n")

    with history_file.open("a", encoding="utf-8") as file:
        file.write(f"{message}\n")


def clear_log() -> None:
    with log_file.open("w", encoding="utf-8") as file:
        file.write("")