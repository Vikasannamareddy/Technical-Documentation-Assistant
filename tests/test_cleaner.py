from app.ingestion.cleaner import clean_text
def test_empty_text():
    assert clean_text("")==""
def test_none_text():
    assert clean_text(None)==""
def test_normal_text():
    assert clean_text("Python is a programming language.")=="Python is a programming language."
def test_windows_line_endings():
    assert clean_text("Python\r\nFastAPI")=="Python\nFastAPI"
def test_carriage_return():
    assert clean_text("Python\rFastAPI")=="Python\nFastAPI"
def test_non_breaking_space():
    assert clean_text("Hello\u00a0World")=="Hello World"
def test_zero_width_space():
    assert clean_text("Py\u200bthon")=="Python"
def test_byte_order_mark():
    assert clean_text("\ufeffPython")=="Python"
def test_control_characters():
    assert clean_text("Py\x00th\x01on")=="Python"
def test_heading_anchor():
    assert "¶" not in clean_text("Heading\n¶\nContent")
def test_excessive_newlines():
    assert clean_text("Python\n\n\n\nFastAPI")=="Python\n\nFastAPI"
def test_trailing_whitespace():
    assert clean_text("Python   \nFastAPI   ")=="Python\nFastAPI"
def test_leading_indentation_preserved():
    text="def greet():\n    return 'Hello'"
    assert clean_text(text)==text
def test_unicode_normalization():
    assert clean_text("Cafe\u0301")=="Café"
def test_idempotent_cleaning():
    text="\ufeffPython\r\n\n\nFastAPI\u200b"
    cleaned=clean_text(text)
    assert clean_text(cleaned)==cleaned
