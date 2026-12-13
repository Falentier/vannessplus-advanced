"""Entity-weighted sparse retrieval. HNSW proposes neighbors; cosine rescoring decides rank."""
import re
from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

MASK = re.compile(r"\[(?:PERSON|EMAIL|CONTACT|NUMBER|LINK|SECRET|TOKEN|PRIVATE|ID|REF|HANDLE|IP|DEVICE|ADDRESS)\]", re.I)
REFERENCE = re.compile(r"(?:\b(?:order|receipt|invoice|booking|ticket|tracking)(?:\s+(?:id|number|no\.?))?|คำสั่งซื้อ|ใบเสร็จ|เลขพัสดุ)\s*[:#-]?\s*([a-z0-9][a-z0-9-]{1,30})\b", re.I)
CITIES = {"bangkok":"bangkok","กรุงเทพ":"bangkok","chiang mai":"chiang mai",
          "เชียงใหม่":"chiang mai","phuket":"phuket","ภูเก็ต":"phuket",
          "pattaya":"pattaya","พัทยา":"pattaya"}
KINDS = {
    "receipt":r"\b(receipt|invoice|payment confirmation|order confirmation)\b|ใบเสร็จ|ยืนยันการสั่งซื้อ",
    "ad":r"\b(sale|discount|promo(?:tion)?|coupon|deal|offer)\b|โปรโมชั่น|ส่วนลด",
    "weather":r"\b(weather|forecast)\b|พยากรณ์อากาศ",
    "hiring":r"\b(interview|recruit|hiring|job opening)\b|สัมภาษณ์|รับสมัคร",
}


def clean(value):
    return " ".join(MASK.sub(" ",value.casefold()).split())


def entities(email):
    s = clean(email.subject)
    b = clean(email.sanitized_body[:900])
    out = {}
    for kind,pattern in KINDS.items():
        if re.search(pattern,s):
            out["purpose"] = kind
            break
    if email.norm_subject.interview_prefix:
        out["purpose"] = "hiring"
    for text in (s,b):
        refs = {x for x in REFERENCE.findall(text) if re.search(r"\d",x)}
        if refs:
            if len(refs)==1:
                out["reference"] = next(iter(refs))
            break
    if out.get("purpose") == "weather":
        cities = {name for alias,name in CITIES.items() if alias in s}
        if len(cities)==1:
            out["city"] = next(iter(cities))
    if out.get("purpose")=="hiring":
        out["level"] = ",".join(sorted(email.norm_subject.seniority_tags)) or "unspecified"
    if email.norm_subject.versions:
        out["version"] = repr(email.norm_subject.versions)
    return out


def vectors(texts, **kwargs):
    try:
        return TfidfVectorizer(dtype=np.float32,sublinear_tf=True,**kwargs).fit_transform(texts)
    except ValueError as err:
        if "empty vocabulary" not in str(err):
            raise
        return csr_matrix((len(texts),1),dtype=np.float32)


def template_slots(subjects):
    """A repeated frame with a single variable token may encode a distinct entity."""
    variants = defaultdict(set)
    frames = []
    for subject in subjects:
        tokens = subject.split()
        choices = {}
        if len(tokens) >= 4:
            for i,word in enumerate(tokens):
                value = word.strip(" :()[]{}.,!?'’“”\"-")
                if not value or value.isdecimal():
                    continue
                frame = (tuple(tokens[:i]),tuple(tokens[i+1:]))
                variants[frame].add(value)
                choices[frame] = value
        frames.append(choices)
    return [{frame:word for frame,word in choices.items() if len(variants[frame])>=3}
            for choices in frames]


class EntityIndex:
    def __init__(self, emails, approximate=True):
        self.emails = emails
        self.fields = [entities(e) for e in emails]
        self.subjects = [clean(e.norm_subject.core) for e in emails]
        self.slots = template_slots(self.subjects)
        bodies = [clean(e.sanitized_body)[:1500] for e in emails]
        self.sub = vectors(self.subjects,analyzer="char_wb",ngram_range=(3,5))
        self.body = vectors(bodies,analyzer="char_wb",ngram_range=(3,5))
        words = vectors(self.subjects,ngram_range=(1,2))
        tags = vectors([list(f"{k}={v}" for k,v in f.items()) for f in self.fields],
                       analyzer=lambda row:row,lowercase=False)
        blocks = [self.sub,words,self.body,tags]
        self.x = normalize(hstack([m*np.sqrt(np.float32(w)) for m,w in
                                  zip(blocks,(.42,.22,.18,.18))],format="csr"))
        self.approximate = approximate
        self.thread_links = [set() for _ in emails]
        ids = {e.message_id.casefold(): e.idx for e in emails if e.message_id}
        for e in emails:
            for ref in [e.in_reply_to, *e.references]:
                j = ids.get((ref or "").casefold())
                if j is not None and j != e.idx:
                    self.thread_links[e.idx].add(j)
                    self.thread_links[j].add(e.idx)
        self.neighbors = self._pools()
        self.compatible = lru_cache(maxsize=50000)(self._compatible)

    def _pools(self):
        n = self.x.shape[0]
        if not self.approximate or n < 3:
            return [range(n)]*n
        from usearch.index import Index
        # Signed feature hashing keeps the dense index bounded for large vocabularies.
        dim = 2048
        rng = np.random.default_rng(417)
        width = self.x.shape[1]
        projection = csr_matrix((rng.choice([-1.,1.],width).astype("f"),
                                 (np.arange(width),rng.integers(dim,size=width))),
                                shape=(width,dim))
        dense = normalize((self.x @ projection).toarray()).astype("f")
        index = Index(ndim=dim,metric="cos",dtype="f32",connectivity=16,
                      expansion_add=96,expansion_search=64)
        index.add(np.arange(n,dtype=np.uint64),dense,threads=1)
        return index.search(dense,min(n,33),threads=1).keys.tolist()

    def _compatible(self,i,j):
        a,b = self.fields[i],self.fields[j]
        if any(a[k]!=b[k] for k in a.keys() & b.keys()):
            return False
        if j in self.thread_links[i]:
            return True
        if a.get("reference") and a["reference"]==b.get("reference"):
            return True
        left,right = self.slots[i],self.slots[j]
        if any(left[k]!=right[k] for k in left.keys() & right.keys()):
            return False
        if self.subjects[i] and self.subjects[i]==self.subjects[j]:
            return True
        sub = float(self.sub[i].multiply(self.sub[j]).sum())
        if sub >= .32:
            return True
        body = float(self.body[i].multiply(self.body[j]).sum())
        return (sub >= .14 and body >= .23) or (sub >= .05 and body >= .68)

    def can_join(self, left, right):
        try:
            from .retrieval import hard_cannot_link_units
        except ImportError:
            from retrieval import hard_cannot_link_units
        return all(self.compatible(min(i,j), max(i,j)) and
                   not hard_cannot_link_units(self.emails[i].norm_subject,self.emails[j].norm_subject)
                   for i in left for j in right)

    def candidates(self, k=5):
        try:
            from .retrieval import CandidateLink, CandidateRecord
        except ImportError:
            from retrieval import CandidateLink, CandidateRecord
        links = self.thread_links
        records = []
        for i,pool in enumerate(self.neighbors):
            js = sorted((set(pool)|links[i])-{i})
            selected = []
            if js:
                sub,body,weighted = [(m[js] @ m[i].T).toarray().ravel()
                                     for m in (self.sub,self.body,self.x)]
                for j,s,b,w in zip(js,sub,body,weighted):
                    if j not in links[i] and w < .10:
                        continue
                    if not self.compatible(min(i,j),max(i,j)):
                        continue
                    selected.append(CandidateLink(j,float(s),float(b),
                        1.0 if j in links[i] else float(w),
                        "header_thread" if j in links[i] else "both"))
            selected.sort(key=lambda v:(-v.combined_sim,v.target_idx))
            records.append(CandidateRecord(i,[v.target_idx for v in selected[:k]],selected[:k],False))
        return records
