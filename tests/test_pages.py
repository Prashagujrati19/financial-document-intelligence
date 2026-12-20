from finsight.parsing.pages import PAGE_NUMBER, resolve_page_numbers


def numbers(result):
    return [n for n, _ in result]


def test_page_number_pattern():
    assert PAGE_NUMBER.match("45").group(1) == "45"
    assert PAGE_NUMBER.match("Integrated Annual Report 2024-25   |   46").group(1) == "46"
    assert PAGE_NUMBER.match("Company Overview | 05").group(1) == "05"
    assert PAGE_NUMBER.match("2013 and the Companies Rules, 2014") is None
    assert PAGE_NUMBER.match("(iv)") is None


def test_sequence_with_gap_is_inferred():
    result = resolve_page_numbers([[1], [2], [], [4]])
    assert numbers(result) == [1, 2, 3, 4]
    assert result[2][1] == "inferred"


def test_leading_pages_without_number():
    assert resolve_page_numbers([[], [], [3], [4]])[:2] == [(None, "none"), (None, "none")]


def test_repeated_navigation_numbers_are_ignored():
    # Footer carries section start pages (4, 150, 294) on every page.
    pages = [[4, 150, 294, n] for n in range(100, 140)]
    assert numbers(resolve_page_numbers(pages)) == list(range(100, 140))


def test_candidate_continuing_sequence_wins():
    result = resolve_page_numbers([[10], [11], [12, 87], [13]])
    assert numbers(result) == [10, 11, 12, 13]


def test_misprinted_number_is_repaired():
    result = resolve_page_numbers([[74], [75], [5], [77], [78]])
    assert numbers(result) == [74, 75, 76, 77, 78]
    assert result[2][1] == "inferred"


def test_restart_of_numbering_is_kept():
    # An appended notice restarts at page 1.
    result = resolve_page_numbers([[452], [453], [1], [2], [3]])
    assert numbers(result) == [452, 453, 1, 2, 3]


def test_pdf_page_map_counts_a_spread_as_two_pages(tmp_path):
    import pymupdf

    from finsight.parsing.pages import pdf_page_map

    doc = pymupdf.open()
    doc.new_page(width=595, height=842)       # portrait: one printed page
    doc.new_page(width=1190, height=842)      # spread: two printed pages
    doc.new_page(width=595, height=842)
    doc.save(tmp_path / "spread.pdf")
    assert pdf_page_map(tmp_path / "spread.pdf") == [1, 2, 2, 3]
