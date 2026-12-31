from decimal import Decimal

def compute_ecl_cents(pd: Decimal, lgd: Decimal, ead_cents: int) -> int:
    clamped_pd = min(max(pd, Decimal("0")), Decimal("1"))
    clamped_lgd = min(max(lgd, Decimal("0")), Decimal("1"))
    return int((Decimal(ead_cents) * clamped_pd * clamped_lgd).quantize(Decimal("1")))

def apply_macro_shock(
    pd: Decimal,
    lgd: Decimal,
    pd_multiplier: Decimal,
    lgd_add: Decimal,
) -> tuple[Decimal, Decimal]:
    shocked_pd = min(max(pd * pd_multiplier, Decimal("0")), Decimal("1"))
    shocked_lgd = min(max(lgd + lgd_add, Decimal("0")), Decimal("0.95"))
    return shocked_pd, shocked_lgd
