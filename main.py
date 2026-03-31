import os
import sys

from core import memory
from core.commands import CommandContext, handle_command
from core.model import load_runtime
from core.persona import load_personas, resolve_initial_persona
from gesture import input as gesture_in
from voice import input as voice_in
from voice import output as voice_out


def _maybe_prompt_toolkit():
    try:
        from prompt_toolkit import PromptSession  # type: ignore
        from prompt_toolkit.key_binding import KeyBindings  # type: ignore
        from prompt_toolkit.patch_stdout import patch_stdout  # type: ignore

        return PromptSession, KeyBindings, patch_stdout
    except Exception:
        return None


def _read_paste_block() -> str:
    print("(paste mode: end with a single line containing /end)")
    lines: list[str] = []
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        line = line.rstrip("\r\n")
        if line.strip().lower() == "/end":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def main() -> None:
    personas = load_personas()
    persona_state = resolve_initial_persona(personas)
    runtime = load_runtime()
    runtime.persona = persona_state.text
    cmd_ctx = CommandContext(personas=personas, persona_state=persona_state, runtime=runtime)

    use_ptk = os.environ.get("USE_PROMPT_TOOLKIT", "1") not in ("0", "false", "False")
    ptk = _maybe_prompt_toolkit() if use_ptk else None
    prompt_session = None
    patch_stdout = None
    if ptk is not None:
        PromptSession, KeyBindings, patch_stdout = ptk
        kb = KeyBindings()

        # Multiline input: Enter inserts newline.
        # Many terminals do not distinguish Ctrl+Enter, so we bind safer defaults:
        # - Ctrl+D to submit
        # - Esc, Enter to submit
        def _submit(event):  # type: ignore[no-untyped-def]
            buf = event.app.current_buffer
            event.app.exit(result=buf.text)

        try:
            @kb.add("c-d")
            def _submit_ctrl_d(event):  # type: ignore[no-untyped-def]
                _submit(event)
        except Exception:
            pass

        try:
            @kb.add("escape", "enter")
            def _submit_esc_enter(event):  # type: ignore[no-untyped-def]
                _submit(event)
        except Exception:
            pass

        prompt_session = PromptSession(
            message="you> ",
            multiline=True,
            prompt_continuation="... ",
            key_bindings=kb,
        )

    print("Interactive chat. Commands: /help, /exit, /reset")
    print(f"(persona: {persona_state.name})")
    if prompt_session is not None:
        print("(multiline input enabled: Ctrl+D or Esc then Enter to send; Enter for newline)")
    if voice_out.tts_available():
        print("Voice out: set VOICE_OUT=1 to enable TTS; use /voices and /voiceout <index|name>")
    if voice_in.stt_available():
        print("Voice in (Vosk): set VOICE_IN=1 and VOSK_MODEL_DIR to enable /voice (VOICE_IN_BACKEND=vosk)")
    if voice_in.whisper_available():
        print("Voice in (Whisper): set VOICE_IN=1 to enable /voice (VOICE_IN_BACKEND=whisper)")
    print("Gestures: set GESTURE_IN=1 to enable /gesture (GESTURE_IN_BACKEND=serial)")

    auto_voice_enabled = voice_in.AUTO_VOICE
    if auto_voice_enabled:
        print("Auto voice: listening each turn (AUTO_VOICE=1). Say 'stop listening' to disable.")

    memory.chat = memory.load_chat_memory()
    if memory.MEMORY_ENABLED:
        mem_path = os.path.abspath(memory.MEMORY_FILE)
        if memory.chat:
            print(f"(memory loaded: {len(memory.chat)} messages from {mem_path})")
        else:
            print(f"(memory enabled: {mem_path})")

    stdout_ctx = patch_stdout() if patch_stdout is not None else None
    try:
        if stdout_ctx is not None:
            stdout_ctx.__enter__()

        while True:
            try:
                if auto_voice_enabled:
                    try:
                        user_text = voice_in.listen_once_any()
                    except Exception as e:
                        print(f"(voice input error) {e}")
                        continue
                    if not user_text:
                        print("(heard nothing)")
                        continue
                    print(f"you> {user_text}")
                else:
                    if prompt_session is not None:
                        user_text = (prompt_session.prompt() or "").strip()
                    else:
                        user_text = input("you> ").strip()
                    if user_text.lower() in ("/paste", "paste", "/multiline", "multiline"):
                        user_text = _read_paste_block()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not user_text:
                continue

            outcome = handle_command(
                user_text,
                cmd_ctx,
                auto_voice_enabled=auto_voice_enabled,
                memory=memory,
                gesture_in=gesture_in,
                voice_in=voice_in,
                voice_out=voice_out,
            )
            if outcome.should_exit:
                break
            if outcome.auto_voice_enabled is not None:
                auto_voice_enabled = outcome.auto_voice_enabled
            if outcome.new_user_text is not None:
                user_text = outcome.new_user_text
            if outcome.handled:
                continue

            memory.chat.append({"role": "user", "content": user_text})
            # Save after user input too, so an interrupt/crash during generation doesn't lose the turn.
            try:
                memory.schedule_chat_memory_save(memory.chat)
            except Exception as e:
                print(f"(memory save failed) {e}")

            if runtime.default_stream:
                print("model> ", end="", flush=True)
                reply = runtime.generate_reply(memory.chat, stream=True)
            else:
                reply = runtime.generate_reply(memory.chat, stream=False)
                print(f"model> {reply}")

            if not reply:
                continue

            memory.chat.append({"role": "assistant", "content": reply})
            try:
                memory.schedule_chat_memory_save(memory.chat)
            except Exception as e:
                print(f"(memory save failed) {e}")

            voice_out.speak(reply)
    finally:
        if stdout_ctx is not None:
            stdout_ctx.__exit__(None, None, None)

    memory.flush_chat_memory()
    memory.shutdown_memory_saver()


if __name__ == "__main__":
    main()
