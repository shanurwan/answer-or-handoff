from aoh.pii import scrub


def test_removes_email_phone_card_and_name():
    text = ("Hi, my name is Maria Lopez, card 21234 00567 8910. Email me at maria.lopez@student.edu "
            "or call (765) 494-2900 about my overdue book.")
    out, counts = scrub(text)
    for secret in ("Maria", "Lopez", "21234", "maria.lopez", "494-2900"):
        assert secret not in out
    assert counts == {"email": 1, "phone": 1, "number": 1, "name": 1}
    assert "overdue book" in out


def test_keeps_years_call_numbers_and_short_numbers():
    text = "Do you have the 2019 edition of QA76.73 P98 on floor 3? Room 214 booking for 4 people."
    out, counts = scrub(text)
    assert out == text
    assert sum(counts.values()) == 0


def test_intl_phone_and_dashed_id():
    out, counts = scrub("Student ID 900-123-456, phone +60 12-345 6789")
    assert "900-123-456" not in out and "6789" not in out
    assert counts["number"] + counts["phone"] == 2


def test_keeps_urls_with_numbers():
    text = "Is https://answers.lib.purdue.edu/faq/436645 still right?"
    assert scrub(text)[0] == text
