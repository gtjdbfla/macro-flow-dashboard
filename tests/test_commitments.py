from src.ai import circular, numbers


def test_amazon_commitments_match_filing_totals():
    t = {k: round(sum(v)) for k, v in numbers.AMZN_COMMIT.items()}
    assert t == {"2025Q3": 1480, "2026Q2": 2673, "2026Q3": 4193}


def test_facts_agree_with_quarterly_constants():
    f = circular.facts()
    ms = f[(f["고리"] == "Microsoft") & (f["기준"] == "2026-09-30")]["내용"].iloc[0]
    assert ms.startswith(f"{numbers.MSFT_LEASES['2026Q3']:,}억")
