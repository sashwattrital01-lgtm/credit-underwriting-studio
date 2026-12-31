from decimal import Decimal
from credit_underwriting_studio.engine import apply_macro_shock, compute_ecl_cents

def test_ecl_and_macro_shock() -> None:
    shocked_pd, shocked_lgd = apply_macro_shock(
        Decimal("0.04"), Decimal("0.45"), Decimal("1.35"), Decimal("0.08")
    )
    assert shocked_pd == Decimal("0.0540")
    assert shocked_lgd == Decimal("0.53")
    assert compute_ecl_cents(shocked_pd, shocked_lgd, 100000000) == 2862000
