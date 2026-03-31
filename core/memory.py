import json
import os
import shutil
import threading
import time


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    if value is None:
        return default
    value = value.strip()
    return value if value else default


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    value = value.strip().lower()
    return value not in ("0", "false", "no", "off", "")


# Chat memory (persist chat history to disk between sessions).
MEMORY_ENABLED = _env_bool("MEMORY_ENABLED", True)
MEMORY_FILE = _env_str("MEMORY_FILE", os.path.join(".", ".guppy_memory.json"))
MEMORY_MAX_MESSAGES = int(os.environ.get("MEMORY_MAX_MESSAGES", "200"))
MEMORY_ASYNC = _env_bool("MEMORY_ASYNC", True)
MEMORY_INDENT = int(os.environ.get("MEMORY_INDENT", "2"))


chat: list[dict[str, str]] = []


def _memory_path() -> str:
    return os.path.abspath(MEMORY_FILE)


def _normalize_chat_for_storage(chat_messages: list[dict[str, str]]) -> list[dict[str, str]]:
    cleaned: list[dict[str, str]] = []
    for m in chat_messages:
        role = (m.get("role") or "").strip()
        content = m.get("content")
        if role not in ("user", "assistant"):
            continue
        if not isinstance(content, str):
            # FIX: log dropped messages instead of silently discarding.
            print(f"(memory: dropping message with role={role!r} and non-string content; type={type(content).__name__})")
            continue
        cleaned.append({"role": role, "content": content})
    if MEMORY_MAX_MESSAGES > 0 and len(cleaned) > MEMORY_MAX_MESSAGES:
        cleaned = cleaned[-MEMORY_MAX_MESSAGES:]
        while cleaned and cleaned[0].get("role") != "user":
            cleaned = cleaned[1:]
    return cleaned


def load_chat_memory() -> list[dict[str, str]]:
    if not MEMORY_ENABLED:
        return []
    path = _memory_path()
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("memory root is not a list")
        return _normalize_chat_for_storage(data)
    except Exception:
        try:
            broken = f"{path}.broken.{int(time.time())}"
            shutil.move(path, broken)
            print(f"(memory file was invalid; moved aside to {broken})")
        except Exception:
            pass
        return []


def save_chat_memory(chat_messages: list[dict[str, str]]) -> None:
    if not MEMORY_ENABLED:
        return
    path = _memory_path()
    tmp = f"{path}.tmp"
    data = _normalize_chat_for_storage(chat_messages)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=(MEMORY_INDENT if MEMORY_INDENT > 0 else None))
    os.replace(tmp, path)


_memory_save_lock = threading.Lock()
_memory_save_event = threading.Event()
_memory_save_quit = threading.Event()
_memory_save_thread = None
_memory_save_latest: list[dict[str, str]] | None = None


def _cancel_pending_memory_save() -> None:
    global _memory_save_latest
    if not MEMORY_ASYNC:
        return
    with _memory_save_lock:
        _memory_save_latest = None
        _memory_save_event.clear()


def _memory_save_worker() -> None:
    global _memory_save_latest
    while not _memory_save_quit.is_set():
        _memory_save_event.wait(timeout=0.5)
        if _memory_save_quit.is_set():
            break
        if not _memory_save_event.is_set():
            continue

        while True:
            with _memory_save_lock:
                snapshot = _memory_save_latest
                _memory_save_latest = None
                _memory_save_event.clear()

            if snapshot is None:
                break

            try:
                save_chat_memory(snapshot)
            except Exception as e:
                print(f"(memory save failed) {e}")
                break


def schedule_chat_memory_save(chat_messages: list[dict[str, str]]) -> None:
    global _memory_save_thread, _memory_save_latest

    if not MEMORY_ENABLED:
        return

    if not MEMORY_ASYNC:
        save_chat_memory(chat_messages)
        return

    snapshot = [m.copy() for m in chat_messages]
    with _memory_save_lock:
        _memory_save_latest = snapshot
        _memory_save_event.set()

    if _memory_save_thread is None or not _memory_save_thread.is_alive():
        _memory_save_quit.clear()
        _memory_save_thread = threading.Thread(target=_memory_save_worker, daemon=True)
        _memory_save_thread.start()


def flush_chat_memory() -> None:
    global _memory_save_latest
    if not MEMORY_ENABLED or not MEMORY_ASYNC:
        return

    with _memory_save_lock:
        snapshot = _memory_save_latest
        _memory_save_latest = None
        _memory_save_event.clear()

    if snapshot is not None:
        try:
            save_chat_memory(snapshot)
        except Exception as e:
            print(f"(memory save failed) {e}")


def shutdown_memory_saver() -> None:
    global _memory_save_thread
    if not MEMORY_ASYNC:
        return
    t = _memory_save_thread
    if t is None:
        return
    _memory_save_quit.set()
    _memory_save_event.set()
    try:
        t.join(timeout=2.0)
    except Exception:
        pass
    _memory_save_thread = None


def clear_chat_memory(*, delete_file: bool) -> None:
    global chat
    chat = []
    if not MEMORY_ENABLED:
        return
    _cancel_pending_memory_save()
    path = _memory_path()
    if delete_file and os.path.exists(path):
        try:
            os.remove(path)
        except Exception as e:
            print(f"(memory delete failed) {e}")
            return
    if not delete_file:
        try:
            save_chat_memory(chat)
        except Exception as e:
            print(f"(memory save failed) {e}")

