"""Shared bookkeeping for native physics samples in Extra progress histories."""


def advance_sample(progress, sample_id, advanced):
    """Count each observed physics sample once; reads do not advance history."""
    if not advanced or sample_id == progress.last_sample:
        return False
    progress.last_sample = sample_id
    progress.samples += 1
    return True
