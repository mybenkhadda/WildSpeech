"""Outcome-blind comparison of verified child transcripts with prompts."""
from __future__ import annotations

import re
from collections import Counter
import numpy as np
import pandas as pd


FUNCTION={"a","an","the","and","or","to","of","in","on","is","was","are","were","he","she","it","they"}


def tokens(value):
    return re.findall(r"[a-z]+(?:'[a-z]+)?",str(value or "").lower())


def _levenshtein(a,b):
    previous=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        current=[i]
        for j,y in enumerate(b,1):current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(x!=y)))
        previous=current
    return previous[-1]


def _lcs(a,b):
    row=[0]*(len(b)+1)
    for x in a:
        old=row.copy()
        for j,y in enumerate(b,1):row[j]=old[j-1]+1 if x==y else max(old[j],row[j-1])
    return row[-1]


def _coverage(expected,observed,predicate):
    target=[x for x in expected if predicate(x)]
    if not target:return np.nan
    have=Counter(observed);hit=0
    for word in target:
        if have[word]>0:hit+=1;have[word]-=1
    return hit/len(target)


def compare_transcript(expected,observed):
    a=tokens(expected);b=tokens(observed);den=max(len(a),1);lcs=_lcs(a,b);edit=_levenshtein(a,b)
    return dict(
        asr_expected_words=len(a),asr_observed_words=len(b),asr_word_count_ratio=len(b)/den,
        asr_word_error_rate=edit/den,asr_word_lcs_ratio=lcs/den,
        asr_content_recall=_coverage(a,b,lambda x:x not in FUNCTION),
        asr_function_recall=_coverage(a,b,lambda x:x in FUNCTION),
        asr_exact_match=float(a==b),asr_empty=float(len(b)==0),
        asr_char_error_rate=_levenshtein(list(" ".join(a)),list(" ".join(b)))/max(len(" ".join(a)),1))


def build_text_features(table):
    required={"uid","expected_text","asr_transcript","status"};missing=required-set(table)
    if missing:raise ValueError(f"Text feature fields missing: {sorted(missing)}")
    rows=[]
    for r in table.itertuples(index=False):
        base={"uid":str(r.uid)}
        if str(r.status).upper()=="VALID":base.update(compare_transcript(r.expected_text,r.asr_transcript))
        rows.append(base)
    return pd.DataFrame(rows)
