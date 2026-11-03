from __future__ import annotations


def names_with_capability(installed: list[dict], capability: str) -> list[str]:
    names = []
    for model in installed:
        if capability in model["capabilities"]:
            names.append(model["name"])
    return sorted(names)


def answer_model_names(installed: list[dict]) -> list[str]:
    return names_with_capability(installed, "completion")


def embedding_model_names(installed: list[dict]) -> list[str]:
    return names_with_capability(installed, "embedding")


def full_model_name(model: str) -> str:
    """Ollama lists "bge-m3" as "bge-m3:latest"."""
    if ":" in model:
        return model
    return f"{model}:latest"


def check_model_is_installed(model: str, available: list[str], kind: str) -> None:
    full_names = []
    for name in available:
        full_names.append(full_model_name(name))

    if full_model_name(model) in full_names:
        return
    raise ValueError(
        f"Cannot use the {kind} model '{model}' because it is not installed. "
        f"Available {kind} models: {', '.join(available) or 'none'}. "
        f"To install it, run: ollama pull {model}"
    )


def choose_from_list(title: str, names: list[str], default: str) -> str:
    if not names:
        raise ValueError(f"No {title} installed. Install one with: ollama pull <name>")
    if default not in names:
        default = names[0]

    print(title)
    for number, name in enumerate(names, start=1):
        marker = " (default)" if name == default else ""
        print(f"  {number}. {name}{marker}")

    while True:
        entry = input(f"Your choice (Enter keeps {default}): ").strip()
        if entry == "":
            return default
        if entry.isdigit() and 1 <= int(entry) <= len(names):
            return names[int(entry) - 1]
        print(f"Type a number from 1 to {len(names)}, or press Enter to keep the default.")
