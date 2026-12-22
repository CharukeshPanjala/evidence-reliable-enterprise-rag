"""Pure saved-answer replay. Evaluation labels stay outside the release decision."""
from thesis_rag.release import decide_release
THRESHOLDS=(0,.2,.4,.6,.8,.9,1)
def replay(saved, labels=None, thresholds=THRESHOLDS):
    """Replay successful saved answers/verdicts; never infer or impute semantic labels.

    saved rows have only raw bytes and verdicts. labels is separate held-out
    complete-answer correctness (True/False/None), not an operational NLI score.
    Caller handles generator abstentions and pipeline failures separately.
    """
    saved=list(saved);labels=[None]*len(saved) if labels is None else list(labels)
    if len(labels)!=len(saved):raise ValueError('Label length mismatch')
    if any(v is not True and v is not False and v is not None for v in labels):raise ValueError('Require boolean or unknown labels')
    if any(set(r)!={'raw','verdicts'} for r in saved):raise ValueError('Require saved raw bytes and verdicts only')
    result=[]
    for threshold in thresholds:
        outputs=[decide_release(r['raw'],tuple(r['verdicts']),threshold=threshold) for r in saved]
        kept=[labels[i] for i,d in enumerate(outputs) if d.status=='released'];n=len(kept)
        errors=sum(x is False for x in kept);unknown=sum(x is None for x in kept)
        result.append(dict(threshold=threshold,N=len(saved),released=n,coverage=n/len(saved) if saved else None,
            known_errors=errors,unknown=unknown,risk=errors/n if n and not unknown else None,
            error_lower=errors/n if n else None,error_upper=(errors+unknown)/n if n else None))
    return result
