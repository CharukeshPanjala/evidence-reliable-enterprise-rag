"""Synthetic replay of reusable mechanics; no neural inference or model scores."""
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from thesis_rag.sources import digest,make_chunks,validate_spans
from thesis_rag.retrieval import fuse_ranks,expand_context
from thesis_rag.generation import build_prompt
from thesis_rag.verification import factual_units,cited_union
from thesis_rag.release import ClaimVerdict,decide_release


class FixtureTokenizer:
    """Word offsets and character counts for fixtures, not a pretrained tokenizer."""
    def __call__(self,text,**kwargs):
        return {'offset_mapping':[m.span() for m in re.finditer(r'\S+',text)]}
    def encode(self,text,**kwargs):
        return list(text)
    def apply_chat_template(self,messages,**kwargs):
        return '\n'.join(m['content'] for m in messages)


def fixtures():
    documents=json.loads((ROOT/'examples/synthetic_documents.json').read_text())
    sources=[]
    for row in documents:
        sha=digest(row['text'].encode());path=row['path']
        sources.append(dict(source_id=digest(path.encode()+b'\0'+bytes.fromhex(sha)),archive_path=path,
            sha256=sha,source_type='synthetic',title=row['title'],text=row['text'],derived=False))
    return sources


def demonstrate():
    tokenizer=FixtureTokenizer();sources=fixtures()
    settings=dict(body_tokens=160,overlap_tokens=32,embedding_max_tokens=512)
    chunks=make_chunks(sources,tokenizer,settings);validate_spans(sources,chunks)
    flat=[c for c in chunks if c['representation']=='flat']
    structured=[c for c in chunks if c['representation']=='structured']
    dense=[1,0,2];lexical=[0,2,1]  # Supplied illustrative ranks, not model retrieval.
    scores=fuse_ranks(dense,lexical,60);hybrid=sorted(scores,key=lambda i:(-scores[i],i))
    selected=[dict(structured[hybrid[0]],citation_id='S1')]
    expanded=expand_context(selected,chunks,sources,1)
    generation=dict(evidence_tokens=3072,prompt_tokens=5120,max_tokens=768,prompt_policy='explicit_evidence_decisions_v1')
    request=dict(question='How many reviewers does the example policy require?',history=[],retrieved=expanded)
    _,supplied,packing=build_prompt(request,tokenizer,generation)
    raw=b'- Changes require two independent reviewers [S1].  \r\n'
    units=factual_units(raw);assert 'two independent reviewers' in cited_union(units[0],supplied)
    passed=decide_release(raw,(ClaimVerdict(True,.95),),threshold=.8)
    rejected=decide_release(raw,(ClaimVerdict(True,.2),),threshold=.8)
    assert passed.output==raw and rejected.output!=raw
    return dict(example_type='Synthetic replay; supplied rankings, fixed answer and supplied verdicts; zero model calls',
        question=request['question'],D_fixture_order=[flat[i]['archive_path'] for i in dense],
        H_fixture_order=[flat[i]['archive_path'] for i in hybrid],HS_selected_evidence=supplied[0]['text'],
        fixed_HS_answer=raw.decode(),passing_verdict_state=passed.status,release_is_byte_exact=passed.output==raw,
        rejecting_verdict_state=rejected.status,rejection_output=rejected.output.decode(),packing=packing)


def section_example():
    from thesis_rag.section_aware import make_section_chunks,validate_section_chunks
    from thesis_rag.saved_score_replay import replay
    class CharacterFixtureTokenizer:
        def encode(self,text,add_special_tokens=False):return list(text)+([0,0] if add_special_tokens else [])
        def __call__(self,text,**kwargs):return {'offset_mapping':[(i,i+1) for i in range(len(text))]}
    documents=json.loads((ROOT/'examples/section_documents.json').read_text());sources=[]
    for d in documents:sources.append(dict(source_id='invented-section-source',archive_path=d['path'],sha256=digest(d['text'].encode()),text=d['text'],title=d['title'],source_type='synthetic'))
    tok=CharacterFixtureTokenizer();settings=dict(body_tokens=40,overlap_tokens=8,embedding_max_tokens=512)
    chunks=make_section_chunks(sources,tok,settings);validate_section_chunks(sources,chunks,tok,settings)
    raw=b'Invented fixed answer [S1].'
    curve=replay([dict(raw=raw,verdicts=[ClaimVerdict(True,.8)])],labels=None)
    return dict(scope='Invented section-boundary fixture and supplied score, not research/model predictions',chunk_count=len(chunks),section_paths=[c['section_path'] for c in chunks],unknown_label_replay=curve)
if __name__=='__main__':
    value=demonstrate();value['HS_S_synthetic_fixture']=section_example();print(json.dumps(value,indent=2))
