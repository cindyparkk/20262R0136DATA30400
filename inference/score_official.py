"""Inference with the verified 364-column tree and the attention ranker."""
from entry import *
from feature import get as sparse_matrix
from rankers import models,rankings,rrf
import scipy.sparse as sp
import lightgbm as lgb
from sklearn.preprocessing import normalize
import official_features_v6 as f
from replay_ranker import Unified,to_device,torch,predict,term_fields
from evaluate6 import norm
from first_swap import first
from window_shift import block
from trial_hub import compare
from trial_taxjoint import pack
import trial_period,trial_term
from train_sets import normalize as standardize
from functools import lru_cache
from csv import writer,reader
import csv
S=BASE/'submission_v1/cache'

class Rerank:
    def __init__(self,test=None,device='cpu'):
        guard()
        self.device=device
        self.test=test
        self.train=meta('train')
        self.fit=np.arange(16000)
        self.word=self.sparse('bm_q')
        self.single=self.sparse('single').sign()
        self.docs=[self.sparse(k).sign() for k in ['doc','title','features','store']]
        period=trial_period.prepare()
        self.year=period[1]
        if test is not None:
            yr=np.array([[np.datetime64(int(u['timestamp']),'ms').astype('datetime64[Y]').astype(int)+1970
                        for u in q['reviews']] for q in test])
            assert yr.shape==(N,5)
            self.year=np.vstack([self.year,yr])
        self.pred=f.year_predictions(period,self.train,self.fit)
        d=normalize(.58*normalize(self.docs[1],norm='l1')+.42*normalize(self.docs[0],norm='l1'),norm='l1')
        self.translation=f.translation_tables(self.word,d,self.train,self.fit)
        log('features_ready',device)
    @lru_cache(maxsize=25)
    def sparse(self,key):
        mat=sparse_matrix(key)
        if self.test is not None and key in ('q','bm_q','bigram_q','char_q','single'):
            other=sp.load_npz(S/(key+'.npz'))
            n=5 if key=='single' else 1
            assert other.shape==(N*n,mat.shape[1]) and mat.shape[0]==20000*n
            assert other.dtype==mat.dtype==np.float32
            mat=sp.vstack([mat,other],format='csr')
            mat.sort_indices()
            assert mat.has_canonical_format
        return mat
def groups():
    # The peer features use 2,000 distinct unlabelled queries at a time as in validation.
    # Fill the last incomplete block with peers from previous blocks; emit each row only once.
    order=np.random.default_rng(730).permutation(N)
    for j in range(0,N,2000):
        base=order[j:j+2000]
        full=np.r_[base,order[:2000-len(base)]]
        assert len(np.unique(full))==len(full)==2000
        yield full,len(base)

