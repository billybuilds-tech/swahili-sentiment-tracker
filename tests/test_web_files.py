from swahili_sentiment.data import ROOT


def test_the_page_has_the_same_example_comments_as_the_command_line_tool():
    example = (ROOT / "examples" / "comments.csv").read_text(encoding="utf-8")
    assert (ROOT / "web" / "comments.csv").read_text(encoding="utf-8") == example
