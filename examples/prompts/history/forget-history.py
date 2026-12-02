#!/usr/bin/env python
"""
Example of a persistent history that can forget entries.

``FileHistory(..., forget_enabled=True)`` adds ``forget_string(text)``, which
removes every saved record exactly equal to ``text`` (including duplicates and
multiline commands), keeps the remaining order and persists the result to
disk.

Run this script, enter a couple of commands, press up-arrow to recall one and
press F5 to delete the recalled command from the history. The already open
prompt immediately stops offering the deleted entry; reopening the script
shows the same result.
"""

from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys


def main():
    our_history = FileHistory(".example-history-file", forget_enabled=True)

    key_bindings = KeyBindings()

    @key_bindings.add(Keys.F5)
    def forget_recalled_command(event):
        """
        Forget the command currently shown in the buffer.

        When the user pressed up-arrow to recall an unedited history entry,
        ``event.current_buffer.text`` is exactly the saved record. The buffer
        itself reconciles automatically: if the recalled record was deleted,
        it returns to the draft being edited before browsing history.
        """
        buffer = event.current_buffer
        removed = our_history.forget_string(buffer.text)
        if removed:
            event.app.output.write(f"\r\nForgot {removed} history entry(ies).\r\n")
            event.app.output.flush()

    # The history needs to be passed to the `PromptSession`. It can't be passed
    # to the `prompt` call because only one history can be used during a
    # session.
    session = PromptSession(history=our_history, key_bindings=key_bindings)

    while True:
        try:
            text = session.prompt("Say something (F5 forgets the recalled command): ")
        except KeyboardInterrupt:
            break
        print(f"You said: {text}")


if __name__ == "__main__":
    main()
