from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
log_file = project_root / "log.txt"
log_file.touch(exist_ok=True)

def write_to_log(text: str) -> None:
    with log_file.open("a", encoding="utf-8") as file:
        print(f"{text}\n")
        file.write(f"{text}\n")

def clear_log() -> None:
    with log_file.open("w", encoding="utf-8") as file:
        file.write("")