"""Product-level feedback features for the third LambdaMART variant.

These features summarise reviews of each product across users. They do not
represent the preferences or history of the user who issued an ESCI query.
The numerical definitions match the original user-feedback training script.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PRODUCTS_PATH = Path("data/processed/evaluable/products.parquet")

# User-derived aggregate feedback, measured at product level.
# These columns do not represent individual user preferences.
USER_FEATURES = [
    "user_feedback_rating_mean",
    "user_feedback_review_count_log",
    "user_feedback_reviewer_count_log",
    "user_feedback_verified_ratio",
]

SOURCE_COLUMNS = [
    "product_id",
    "mean_rating",
    "review_count",
    "reviewer_count",
    "verified_review_count",
]

#function to load product feedback features from a parquet file
def load_product_feedback(path: str | Path = PRODUCTS_PATH) -> pd.DataFrame:
    """Load one feedback feature row per product from the prepared catalogue.

    The original formulas are preserved: log1p for review/reviewer counts,
    and zero for the verified ratio when the review count is zero.
    """
    products = pd.read_parquet(path, columns=SOURCE_COLUMNS)

    if products["product_id"].duplicated().any():
        raise ValueError("Duplicate product_id in products.parquet")

    products["user_feedback_rating_mean"] = products["mean_rating"]
    products["user_feedback_review_count_log"] = np.log1p(products["review_count"])
    products["user_feedback_reviewer_count_log"] = np.log1p(products["reviewer_count"])
    #user_feedback_verified_ratio is defined as verified_review_count / review_count, with 0 when review_count is 0
    products["user_feedback_verified_ratio"] = (
        products["verified_review_count"]
        / products["review_count"].replace(0, np.nan)
    ).fillna(0.0)

    if not np.isfinite(products[USER_FEATURES].to_numpy(dtype="float64")).all():
        raise ValueError("Non-finite product feedback features")

    return products[["product_id", *USER_FEATURES]]


def main() -> None:
    """Read and validate feedback features without altering the source data."""
    parser = argparse.ArgumentParser(description="Validate product feedback features")
    parser.add_argument("--products", type=Path, default=PRODUCTS_PATH)
    args = parser.parse_args()

    feedback = load_product_feedback(args.products)
    print(f"Products: {len(feedback):,}")
    print(f"Features: {', '.join(USER_FEATURES)}")
    print("First three product rows:")
    print(feedback.head(3).to_string(index=False))
    print("USER FEEDBACK FEATURE TEST OK")


if __name__ == "__main__":
    main()
