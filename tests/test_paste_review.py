"""
Tests for the multiline bracketed paste review workflow.

See `Buffer.review_multiline_paste`, `Buffer.pending_pastes` and
`Buffer.review_paste`.
"""

from __future__ import annotations

import pytest

from prompt_toolkit.buffer import Buffer
from prompt_toolkit.document import Document
from prompt_toolkit.layout.processors import PasteReviewProcessor
from prompt_toolkit.styles.defaults import default_ui_style


def _buffer(**kwargs) -> Buffer:
    return Buffer(review_multiline_paste=True, multiline=True, **kwargs)


@pytest.fixture
def buff() -> Buffer:
    buffer = _buffer()
    buffer.handle_bracketed_paste("a\nb")
    return buffer


# ---------------------------------------------------------------------------
# Paste registration and pending_pastes()
# ---------------------------------------------------------------------------


def test_disabled_by_default():
    buff = Buffer()
    assert buff.review_multiline_paste() is False
    assert buff.pending_pastes() == {}
    # Reviewing is meaningless when the mode is off.
    with pytest.raises(ValueError):
        buff.review_paste(1, accept=True)


def test_single_line_paste_is_not_marked():
    buff = _buffer()
    buff.handle_bracketed_paste("hello world")
    assert buff.text == "hello world"
    assert buff.pending_pastes() == {}


def test_multiline_paste_is_marked_and_ids_increment():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")
    buff.handle_bracketed_paste("c\nd")

    pending = buff.pending_pastes()
    assert pending == {1: [(0, 3)], 2: [(3, 6)]}
    # Ids start at one.
    assert sorted(pending) == [1, 2]


def test_crlf_is_normalized():
    buff = _buffer()
    buff.handle_bracketed_paste("a\r\nb")
    assert buff.text == "a\nb"
    assert buff.pending_pastes() == {1: [(0, 3)]}


def test_single_line_buffer_folds_newlines_and_skips_review():
    buff = Buffer(review_multiline_paste=True, multiline=False)
    buff.handle_bracketed_paste("a\nb")
    assert buff.text == "a b"
    assert buff.pending_pastes() == {}


def test_typed_text_interleaves_ranges():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")  # marks id 1 on 0..3
    buff.insert_text("X")  # appended at the end, ordinary text
    buff.cursor_position = 1
    buff.insert_text("Y")  # inserted inside the paste

    # Typed text splits the paste range into two pieces.
    assert buff.text == "aY\nbX"
    assert buff.pending_pastes() == {1: [(0, 1), (2, 4)]}


def test_deleted_paste_has_no_ranges_but_stays_unknown_id():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")
    # Delete every character of the paste manually.
    buff.delete_before_cursor(len("a\nb"))
    assert buff.text == ""
    assert buff.pending_pastes() == {}
    # The id is still a valid, undecided paste.
    buff.review_paste(1, accept=True)  # must not raise


def test_pending_ranges_are_sorted_and_half_open():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")
    buff.insert_text("Z")
    buff.cursor_position = 0
    buff.insert_text("Q")
    ranges = buff.pending_pastes()[1]
    assert ranges == sorted(ranges)
    for start, end in ranges:
        assert 0 <= start < end <= len(buff.text)


# ---------------------------------------------------------------------------
# review_paste() argument validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("paste_id", ["1", 1.0, True, None, [1]])
def test_review_paste_rejects_bad_id_type(buff, paste_id):
    with pytest.raises(ValueError):
        buff.review_paste(paste_id, accept=True)  # type: ignore[arg-type]
    # Draft untouched.
    assert buff.text == "a\nb"


@pytest.mark.parametrize("accept", ["yes", 1, 0, None])
def test_review_paste_rejects_bad_accept_type(buff, accept):
    with pytest.raises(ValueError):
        buff.review_paste(1, accept=accept)  # type: ignore[arg-type]
    assert buff.text == "a\nb"


def test_review_paste_unknown_id():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")
    for bad_id in (0, 2, 99, -1):
        with pytest.raises(ValueError):
            buff.review_paste(bad_id, accept=True)
    # Draft untouched.
    assert buff.text == "a\nb"


def test_review_paste_cannot_be_decided_twice():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")
    buff.review_paste(1, accept=True)
    with pytest.raises(ValueError):
        buff.review_paste(1, accept=True)
    with pytest.raises(ValueError):
        buff.review_paste(1, accept=False)


# ---------------------------------------------------------------------------
# Accept / reject semantics
# ---------------------------------------------------------------------------


def test_accept_clears_pending_but_keeps_text():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")
    result = buff.review_paste(1, accept=True)
    assert result is None
    assert buff.text == "a\nb"
    assert buff.pending_pastes() == {}
    # The characters are now ordinary text.
    assert set(buff._paste_marks) == {0}


def test_reject_removes_paste_characters_but_keeps_typed_text():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")  # positions 0..3
    buff.insert_text("keep")
    buff.cursor_position = 1
    buff.insert_text("M")
    # text == "aM\nbkeep", paste chars at 0, 2, 3; typed "M" at 1, "keep" at 4..8
    assert buff.text == "aM\nbkeep"

    buff.review_paste(1, accept=False)
    assert buff.text == "Mkeep"
    assert buff.pending_pastes() == {}
    assert set(buff._paste_marks) == {0}


def test_reject_adjusts_cursor_position():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nbc")  # length 4, cursor ends at 4
    buff.insert_text("Z")  # typed char after the paste, cursor at 5
    # Move cursor onto the typed char.
    buff.cursor_position = 5
    buff.review_paste(1, accept=False)
    assert buff.text == "Z"
    # Four paste characters were before the cursor; cursor shifts back.
    assert buff.cursor_position == 1


def test_reject_cursor_inside_paste():
    buff = _buffer()
    buff.handle_bracketed_paste("abc\ndef")
    buff.cursor_position = 2  # inside the paste
    buff.review_paste(1, accept=False)
    assert buff.text == ""
    assert buff.cursor_position == 0


def test_reject_keeps_other_pastes():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")  # id 1, 0..3
    buff.handle_bracketed_paste("c\nd")  # id 2, 3..6
    buff.review_paste(1, accept=False)
    assert buff.text == "c\nd"
    assert buff.pending_pastes() == {2: [(0, 3)]}
    buff.review_paste(2, accept=True)
    assert buff.pending_pastes() == {}
    assert buff.text == "c\nd"


def test_reject_with_no_remaining_characters_is_a_noop():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")
    buff.delete_before_cursor(3)
    # Rejecting an already-deleted paste still records the decision.
    buff.review_paste(1, accept=False)
    assert buff.text == ""
    with pytest.raises(ValueError):
        buff.review_paste(1, accept=True)


# ---------------------------------------------------------------------------
# Submission is blocked while pending characters exist
# ---------------------------------------------------------------------------


def test_validate_and_handle_blocked_while_pending():
    accepted = []
    buff = _buffer(accept_handler=lambda b: accepted.append(b.text) or True)
    buff.handle_bracketed_paste("a\nb")

    with pytest.raises(ValueError):
        buff.validate_and_handle()
    assert accepted == []

    buff.review_paste(1, accept=True)
    buff.validate_and_handle()
    assert accepted == ["a\nb"]


def test_accept_line_named_command_stays_in_round():
    from prompt_toolkit.key_binding.bindings.named_commands import get_by_name

    class Dummy:
        def __init__(self, buffer):
            self.current_buffer = buffer

    buff = _buffer(accept_handler=lambda b: True)
    buff.handle_bracketed_paste("a\nb")
    binding = get_by_name("accept-line")
    # No exception, no accept call. Invoke the wrapped handler directly to
    # avoid the Binding's application bookkeeping.
    binding.handler(Dummy(buff))
    assert buff.text == "a\nb"


# ---------------------------------------------------------------------------
# Other text modifying entry points refuse while pending
# ---------------------------------------------------------------------------


def test_disallowed_mutations_raise_while_pending():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")

    with pytest.raises(ValueError):
        buff.text = "new text"
    with pytest.raises(ValueError):
        buff.set_document(Document("new text"))
    with pytest.raises(ValueError):
        buff.transform_current_line(str.upper)
    with pytest.raises(ValueError):
        buff.transform_region(0, 1, str.upper)
    with pytest.raises(ValueError):
        buff.swap_characters_before_cursor()
    with pytest.raises(ValueError):
        from prompt_toolkit.clipboard import ClipboardData

        buff.paste_clipboard_data(ClipboardData(text="xyz"))
    with pytest.raises(ValueError):
        buff.go_to_history(0)
    with pytest.raises(ValueError):
        buff.history_backward()
    with pytest.raises(ValueError):
        buff.history_forward()
    with pytest.raises(ValueError):
        buff.open_in_editor()

    # Draft unchanged after the failed attempts.
    assert buff.text == "a\nb"
    assert buff.pending_pastes() == {1: [(0, 3)]}


def test_cursor_movement_insert_and_delete_remain_allowed():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")
    buff.cursor_left()
    buff.cursor_right()
    buff.insert_text("X")
    assert "X" in buff.text
    buff.delete_before_cursor(1)
    assert "X" not in buff.text
    buff.delete()
    # Still pending.
    assert 1 in buff.pending_pastes()


# ---------------------------------------------------------------------------
# Undo / redo
# ---------------------------------------------------------------------------


def test_undo_redo_round_trip_keeps_pending_state():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")
    buff.save_to_undo_stack()
    buff.insert_text("more")
    assert buff.text == "a\nbmore"

    buff.undo()
    assert buff.text == "a\nb"
    assert buff.pending_pastes() == {1: [(0, 3)]}

    buff.redo()
    assert buff.text == "a\nbmore"
    # The restored paste characters are still pending; "more" is typed text.
    assert buff.pending_pastes() == {1: [(0, 3)]}


def test_review_decisions_survive_undo_and_redo():
    buff = _buffer()
    # Build a snapshot that already contains both the paste and typed text.
    buff.handle_bracketed_paste("a\nb")
    buff.insert_text("more")
    buff.save_to_undo_stack()
    # Modify and save again, so undo lands on the snapshot above.
    buff.insert_text("!")

    # Reject the paste; its characters disappear but the typed text stays.
    buff.review_paste(1, accept=False)
    assert buff.text == "more!"

    # Undo back to the snapshot that still contains the paste characters.
    # The rejected paste must not come back, but the typed text must.
    buff.undo()
    assert buff.text == "more"
    assert buff.pending_pastes() == {}

    buff.redo()
    assert buff.text == "more!"


def test_rejected_paste_gone_even_when_older_snapshot_only_held_the_paste():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")
    buff.save_to_undo_stack()
    buff.insert_text("more")
    buff.review_paste(1, accept=False)
    assert buff.text == "more"

    # The only undo snapshot predates the typed text. Undoing must not
    # resurrect the rejected paste; it yields an empty draft instead.
    buff.undo()
    assert buff.text == ""
    assert buff.pending_pastes() == {}


def test_rejected_characters_deleted_before_review_stay_gone_after_undo():
    buff = _buffer()
    buff.handle_bracketed_paste("hello\nworld")  # 11 characters
    buff.save_to_undo_stack()
    # Delete part of the paste while it is still undecided. The cursor is at
    # the end, so `delete_before_cursor` removes characters from the tail.
    buff.delete_before_cursor(5)
    assert buff.text == "hello\n"

    # Reject what remains; the whole paste (including the already deleted
    # part) is now rejected.
    buff.review_paste(1, accept=False)
    assert buff.text == ""

    # Undo restores a snapshot that still contained the deleted paste
    # characters. They must not come back, because the paste was rejected.
    buff.undo()
    assert buff.text == ""
    assert buff.pending_pastes() == {}


def test_interleaved_typed_text_survives_reject_and_undo():
    buff = _buffer()
    buff.handle_bracketed_paste("ab\ncd")
    buff.save_to_undo_stack()
    buff.cursor_position = 2
    buff.insert_text("XYZ")
    buff.save_to_undo_stack()

    buff.review_paste(1, accept=False)
    assert buff.text == "XYZ"

    buff.undo()
    # The typed text survives; none of the rejected paste returns.
    assert buff.text == "XYZ"
    assert buff.pending_pastes() == {}

    buff.redo()
    assert buff.text == "XYZ"


def test_accepted_paste_survives_undo():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")
    buff.save_to_undo_stack()
    buff.insert_text("more")
    buff.review_paste(1, accept=True)

    buff.undo()
    # The accepted paste text remains submittable.
    assert buff.text == "a\nb"
    assert buff.pending_pastes() == {}
    assert set(buff._paste_marks) == {0}


def test_paste_deleted_then_restored_by_undo_is_still_pending():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")
    buff.save_to_undo_stack()
    # Delete the whole paste while still undecided.
    buff.delete_before_cursor(3)
    assert buff.pending_pastes() == {}

    buff.undo()
    assert buff.text == "a\nb"
    assert buff.pending_pastes() == {1: [(0, 3)]}


def test_review_decision_cannot_be_undone():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")
    buff.save_to_undo_stack()
    buff.review_paste(1, accept=False)
    assert buff.text == ""
    # Undo has nothing that would restore the rejected paste.
    buff.undo()
    assert buff.text == ""
    with pytest.raises(ValueError):
        buff.review_paste(1, accept=True)


# ---------------------------------------------------------------------------
# Reset ends the review round
# ---------------------------------------------------------------------------


def test_reset_invalidates_old_ids():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")
    buff.reset()
    assert buff.pending_pastes() == {}
    assert buff._paste_marks == []
    with pytest.raises(ValueError):
        buff.review_paste(1, accept=True)

    # New round starts numbering again at 1.
    buff.handle_bracketed_paste("c\nd")
    assert list(buff.pending_pastes()) == [1]


# ---------------------------------------------------------------------------
# Rendering processor and style
# ---------------------------------------------------------------------------


def test_paste_review_processor_marks_pending_fragments():
    buff = _buffer()
    buff.handle_bracketed_paste("a\nb")

    class DummyControl:
        pass

    control = DummyControl()
    control.buffer = buff

    from prompt_toolkit.layout.processors import TransformationInput

    doc = buff.document
    ti = TransformationInput(
        buffer_control=control,
        document=doc,
        lineno=0,
        source_to_display=lambda i: i,
        fragments=[("", "a")],
        width=80,
        height=10,
    )
    transformation = PasteReviewProcessor().apply_transformation(ti)
    style, text = transformation.fragments[0][0], transformation.fragments[0][1]
    assert text == "a"
    assert "paste-review.pending" in style


def test_paste_review_processor_noop_without_pending():
    buff = Buffer(multiline=True)
    buff.insert_text("hello")

    class DummyControl:
        pass

    control = DummyControl()
    control.buffer = buff

    from prompt_toolkit.layout.processors import TransformationInput

    ti = TransformationInput(
        buffer_control=control,
        document=buff.document,
        lineno=0,
        source_to_display=lambda i: i,
        fragments=[("", "hello")],
        width=80,
        height=10,
    )
    transformation = PasteReviewProcessor().apply_transformation(ti)
    assert all("paste-review" not in frag[0] for frag in transformation.fragments)


def test_default_style_contains_paste_review_entry():
    style = default_ui_style()
    # The class name must be resolvable by the default style.
    assert style.get_attrs_for_style_str("class:paste-review.pending") is not None


# ---------------------------------------------------------------------------
# PromptSession integration (real key processing)
# ---------------------------------------------------------------------------


PASTE_START = "\x1b[200~"
PASTE_END = "\x1b[201~"
F2 = "\x1bOQ"
F3 = "\x1bOR"


def _feed_session(text: str, **session_kwargs):
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from prompt_toolkit.shortcuts import PromptSession

    with create_pipe_input() as inp:
        inp.send_text(text)
        session = PromptSession(input=inp, output=DummyOutput(), **session_kwargs)
        result = session.prompt()
    return result, session


def test_session_wiring_is_off_by_default():
    from prompt_toolkit.shortcuts import PromptSession

    session = PromptSession()
    assert session.default_buffer.review_multiline_paste() is False
    assert session.review_multiline_paste is False


def test_session_single_line_paste_submits_normally():
    result, _ = _feed_session(
        f"{PASTE_START}hello world{PASTE_END}\r",
        review_multiline_paste=True,
    )
    assert result == "hello world"


def test_session_multiline_paste_blocks_enter_then_accepts():
    # First Enter (the trailing \r after the paste) must stay in the round;
    # the custom accept key binding then clears the review, after which
    # Enter submits.
    from prompt_toolkit.key_binding import KeyBindings

    bindings = KeyBindings()

    @bindings.add("f2")
    def _accept_pending(event):
        for paste_id in event.app.current_buffer.pending_pastes():
            event.app.current_buffer.review_paste(paste_id, accept=True)

    result, session = _feed_session(
        f"{PASTE_START}hello\nworld{PASTE_END}\r{F2}\x1b\r",
        review_multiline_paste=True,
        multiline=True,
        key_bindings=bindings,
    )
    assert result == "hello\nworld\n"
    assert session.default_buffer.pending_pastes() == {}


def test_session_multiline_paste_rejected_by_custom_binding():
    from prompt_toolkit.key_binding import KeyBindings

    bindings = KeyBindings()

    @bindings.add("f3")
    def _reject_pending(event):
        for paste_id in event.app.current_buffer.pending_pastes():
            event.app.current_buffer.review_paste(paste_id, accept=False)

    # Type some text first, so we can verify it survives the rejection.
    result, session = _feed_session(
        f"typed{PASTE_START}hello\nworld{PASTE_END}{F3}\x1b\r",
        review_multiline_paste=True,
        multiline=True,
        key_bindings=bindings,
    )
    assert result == "typed"


def test_session_enter_does_not_submit_while_pending():
    # In single line mode Enter is the submit key. While a paste is pending
    # several Enters must all stay in the round; only after the accept
    # binding does Enter submit.
    from prompt_toolkit.key_binding import KeyBindings

    bindings = KeyBindings()

    @bindings.add("f2")
    def _accept_pending(event):
        for paste_id in event.app.current_buffer.pending_pastes():
            event.app.current_buffer.review_paste(paste_id, accept=True)

    # Single line buffer: the multiline paste gets its newlines folded into
    # spaces, so it would not be marked for review. Use a multiline buffer
    # here and submit with Escape-Enter instead.
    result, _ = _feed_session(
        f"{PASTE_START}a\nb{PASTE_END}\x1b\r\x1b\r {F2}\x1b\r",
        review_multiline_paste=True,
        multiline=True,
        key_bindings=bindings,
    )
    assert result == "a\nb "


def test_session_vi_mode_submit_also_blocked_while_pending():
    from prompt_toolkit.enums import EditingMode
    from prompt_toolkit.key_binding import KeyBindings

    bindings = KeyBindings()

    @bindings.add("f2")
    def _accept_pending(event):
        for paste_id in event.app.current_buffer.pending_pastes():
            event.app.current_buffer.review_paste(paste_id, accept=True)

    result, _ = _feed_session(
        f"{PASTE_START}a\nb{PASTE_END}\x1b\r{F2}\x1b\r",
        review_multiline_paste=True,
        multiline=True,
        editing_mode=EditingMode.VI,
        key_bindings=bindings,
    )
    assert result == "a\nb"


def test_session_password_masking_keeps_review_style():
    # With a password field, the processor chain still applies the review
    # style on top of the masking characters.
    from prompt_toolkit.filters import Condition
    from prompt_toolkit.layout.processors import (
        ConditionalProcessor,
        PasswordProcessor,
        PasteReviewProcessor,
    )

    chain = [
        ConditionalProcessor(PasswordProcessor(), Condition(lambda: True)),
        ConditionalProcessor(PasteReviewProcessor(), Condition(lambda: True)),
    ]
    buff = Buffer(review_multiline_paste=True, multiline=True)
    buff.handle_bracketed_paste("a\nb")

    class DummyControl:
        pass

    control = DummyControl()
    control.buffer = buff

    from prompt_toolkit.layout.processors import TransformationInput

    ti = TransformationInput(
        buffer_control=control,
        document=buff.document,
        lineno=0,
        source_to_display=lambda i: i,
        fragments=[("", "a")],
        width=80,
        height=10,
    )
    # Password first, then review.
    masked = chain[0].apply_transformation(ti)
    ti2 = TransformationInput(
        buffer_control=control,
        document=buff.document,
        lineno=0,
        source_to_display=lambda i: i,
        fragments=masked.fragments,
        width=80,
        height=10,
    )
    reviewed = chain[1].apply_transformation(ti2)
    style, text = reviewed.fragments[0][0], reviewed.fragments[0][1]
    assert text == "*"  # masked
    assert "paste-review.pending" in style  # review style still applied


def test_async_prompt_respects_pending_review():
    import asyncio

    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.output import DummyOutput
    from prompt_toolkit.shortcuts import PromptSession

    bindings = KeyBindings()

    @bindings.add("f2")
    def _accept_pending(event):
        for paste_id in event.app.current_buffer.pending_pastes():
            event.app.current_buffer.review_paste(paste_id, accept=True)

    async def main():
        with create_pipe_input() as inp:
            inp.send_text(f"{PASTE_START}hello\nworld{PASTE_END}\x1b\r{F2}\x1b\r")
            session = PromptSession(
                input=inp,
                output=DummyOutput(),
                review_multiline_paste=True,
                multiline=True,
                key_bindings=bindings,
            )
            return await session.prompt_async()

    result = asyncio.run(main())
    # The first Escape-Enter was swallowed while the paste was still pending,
    # so no newline was inserted; the second one submits after the review.
    assert result == "hello\nworld"
