"""Review-evidence features used by the review-aware LambdaMART models.


Evidence consists of retrieved review *chunks*, not necessarily distinct
reviews. At most ``k`` chunks per query-product pair are summarised.
"""

import numpy as np

REVIEW_FEATURES = [
    'review_sim_max',
    'review_sim_mean_top5',
    'review_sim_std_top5',
    'review_support_top5',
    'review_evidence_count',
]


def review_features(evidence, k):
    """Summarise the similarity scores of the first ``k`` evidence chunks.

    ``evidence`` is a sequence of dictionaries with a ``similarity`` key.
    Empty evidence yields five zero-valued features. The standard deviation
    uses NumPy's default population definition (ddof=0). Negative similarity
    values are included in the mean/std but contribute zero to support.
    """
    scores = np.array([float(x['similarity']) for x in evidence[:k]], dtype=np.float64)
    if not scores.size:
        return dict(zip(REVIEW_FEATURES, [0.0] * 5))
    return {
        'review_sim_max': float(scores.max()),
        'review_sim_mean_top5': float(scores.mean()),
        'review_sim_std_top5': float(scores.std()),
        'review_support_top5': float(np.maximum(scores, 0).sum()),
        'review_evidence_count': float(scores.size),
    }
