def prepare_messages(chat, persona):
    if not chat:
        return chat

    prepared = [m.copy() for m in chat]

    if prepared[0]["role"] != "user":
        prepared.insert(0, {"role": "user", "content": persona})
        return prepared

    if not prepared[0]["content"].startswith(persona):
        prepared[0]["content"] = persona + "\n\n" + prepared[0]["content"]

    return prepared