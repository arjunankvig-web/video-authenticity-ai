# Scores above this are labelled "Real". The pose score used to be stuck at 0, so
# totals only reached 0.75 and the cut-off was 0.4. This is the same cut-off on
# the full 0-1 scale (0.4 / 0.75).
REAL_CUTOFF = 0.533


def compute_score(motion, pose, physics):
    """Compute overall authenticity score.
    Lower scores indicate AI-generated content.

    pose is None when no person could be tracked. The other scores then share
    its weight, so videos without people are not marked down."""
    # More weight on motion since AI videos have characteristic motion artifacts
    weights = {
        "motion": 0.5,
        "pose": 0.25,
        "physics": 0.25
    }
    
    scores = {"motion": motion, "pose": pose, "physics": physics}
    available = {name: value for name, value in scores.items() if value is not None}

    # Clamp each score to 0-1 and take the weighted average
    total = sum(max(0, min(1, value)) * weights[name] for name, value in available.items())
    return round(total / sum(weights[name] for name in available), 3)
