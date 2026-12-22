"""HS-S retrieval adapter over explicitly supplied cached vectors; no inference."""
import time

from thesis_rag.retrieval import question_facets, stable_ranks, fuse_ranks, select_candidates
from thesis_rag.section_aware import POLICY, expand_section_context
from thesis_rag.sources import WORD


def retrieve_section_aware(question, chunks, sources, passage_vectors, query_vectors, settings):
    """Use frozen facet/RRF/source-selection policies with section-local expansion.

    query_vectors must encode question_facets(question, contextual=True), in order.
    The calling index loader must bind vector rows to the chunk manifest and the
    pinned encoder revision. This adapter does not generate or embed anything.
    """
    import numpy as np
    from rank_bm25 import BM25Okapi
    if set(question) != {'question_id', 'question', 'history'} or not question['question'].strip():
        raise ValueError('Require a runtime-only question projection')
    if settings.get('query_policy') != 'facets-v2-context' or settings.get('selection_policy') != 'document_pool':
        raise ValueError('This adapter preserves the approved query and source-selection policies')
    if not chunks or any(r.get('section_policy') != POLICY or r.get('representation') != 'structured' for r in chunks):
        raise ValueError('Require prepared HS-S chunk rows')
    if len({r['chunk_id'] for r in chunks}) != len(chunks):
        raise ValueError('Duplicate chunk identities')
    views = question_facets(question['question'], contextual=True)
    pv, qv = np.asarray(passage_vectors), np.asarray(query_vectors)
    if pv.ndim != 2 or qv.ndim != 2 or pv.shape[0] != len(chunks) or qv.shape != (len(views), pv.shape[1]):
        raise ValueError('Cached vector shape/identity mismatch')
    if not np.isfinite(pv).all() or not np.isfinite(qv).all():
        raise ValueError('Nonfinite vectors')
    started = time.perf_counter()
    lexical = BM25Okapi([WORD.findall(r['text'].casefold()) for r in chunks])
    lists = []; base_dense = None; base_lexical = None
    for i, (view, vector) in enumerate(zip(views, qv)):
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            dense_scores = pv @ vector
        if not np.isfinite(dense_scores).all():
            raise ValueError('Nonfinite dense scores')
        lexical_scores = lexical.get_scores(WORD.findall(view.casefold()))
        lists += [stable_ranks(dense_scores, chunks, settings['candidate_depth']),
                  stable_ranks(lexical_scores, chunks, settings['candidate_depth'])]
        if i == 0:
            base_dense, base_lexical = dense_scores, lexical_scores
    fused = {}
    for ranking in lists:
        for rank, index in enumerate(ranking, 1):
            fused[index] = fused.get(index, 0) + 1 / (settings['rrf_constant'] + rank)
    ranking = sorted(fused, key=lambda i: (-fused[i], chunks[i]['chunk_id']))[:settings['candidate_depth']]
    candidate_ranks = {index: rank for rank, index in enumerate(ranking, 1)}
    indices = select_candidates(ranking, chunks, settings['k'], settings['selection_policy'], settings['max_per_source'])
    selected = [dict(chunks[i], rank=n, selected_rank=n, candidate_rank=candidate_ranks[i],
                     dense_score=float(base_dense[i]), lexical_score=float(base_lexical[i]), fusion_score=fused[i])
                for n, i in enumerate(indices, 1)]
    supplied = expand_section_context(selected, chunks, sources, settings['context_neighbor_chunks'])
    return dict(question_id=question['question_id'], condition='clean', configuration='HS-S',
        question=question['question'], history=question['history'],
        ranked_candidates=[dict(chunk_id=chunks[i]['chunk_id'], rank=n) for n, i in enumerate(ranking, 1)],
        retrieved=supplied, selection_policy=settings['selection_policy'], query_policy=settings['query_policy'],
        section_policy=POLICY, retrieval_seconds=time.perf_counter()-started)
