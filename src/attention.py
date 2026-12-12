"""Module 2: deterministic NumPy scaled dot-product self-attention demo."""
import numpy as np
import matplotlib.pyplot as plt
from src.config import FIGURES_DIR, OUTPUT_DIR
VOCAB=('A','C','G','U'); EMBED_DIM=8
_rng=np.random.default_rng(42)
EMBEDDING_TABLE={base:_rng.normal(size=EMBED_DIM) for base in VOCAB}


def encode_sequence(sequence: str) -> np.ndarray:
    sequence=sequence.upper().strip()
    if not 5 <= len(sequence) <= 50:
        raise ValueError('Sequence length must be between 5 and 50 bases.')
    invalid=sorted(set(sequence)-set(VOCAB))
    if invalid: raise ValueError(f'Invalid nucleotide(s): {invalid}. Allowed characters are A, C, G, U.')
    return np.stack([EMBEDDING_TABLE[b] for b in sequence])


def softmax(x):
    z=x-np.max(x,axis=-1,keepdims=True); e=np.exp(z); return e/e.sum(axis=-1,keepdims=True)


def self_attention(X: np.ndarray, d_k: int=EMBED_DIM, seed: int=42):
    rng=np.random.default_rng(seed); seq_len,embed_dim=X.shape
    Wq=rng.normal(0,.1,(embed_dim,d_k)); Wk=rng.normal(0,.1,(embed_dim,d_k)); Wv=rng.normal(0,.1,(embed_dim,d_k))
    Q=X@Wq; K=X@Wk; V=X@Wv
    scores=(Q@K.T)/np.sqrt(d_k); weights=softmax(scores); output=weights@V
    assert weights.shape==(seq_len,seq_len) and np.allclose(weights.sum(axis=1),1.0)
    return weights,output


def plot_attention(weights,sequence,save_path=FIGURES_DIR/'attention_heatmap.png'):
    fig,ax=plt.subplots(figsize=(8,6)); im=ax.imshow(weights,cmap='viridis',aspect='auto')
    ax.set_xticks(range(len(sequence)),list(sequence)); ax.set_yticks(range(len(sequence)),list(sequence))
    ax.set_xlabel('Attending TO position'); ax.set_ylabel('Attending FROM position'); ax.set_title('mRNA Sequence Self-Attention Weights')
    fig.colorbar(im,ax=ax,label='Attention weight'); fig.tight_layout(); fig.savefig(save_path,dpi=160); plt.close(fig)

if __name__=='__main__':
    sequence='ACGUACGUACGGCUA'; X=encode_sequence(sequence); weights,out=self_attention(X)
    np.savez(OUTPUT_DIR/'attention_result.npz',weights=weights,output=out,sequence=sequence)
    plot_attention(weights,sequence); print('Attention shape:',weights.shape,'Row sums:',weights.sum(axis=1))
