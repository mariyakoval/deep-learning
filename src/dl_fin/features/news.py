"""Daily news features for the model: FinBERT sentiment, a has-news flag, and PCA of the FinBERT embedding.
PCA is fit on train-split days only."""
import pandas as pd
from sklearn.decomposition import PCA
from .. import config as C

def build_news_features(emb: pd.DataFrame, n_pc=16) -> pd.DataFrame:
    cls, sent = emb.iloc[:, :768].values, emb.iloc[:, 768:].values   # [CLS(768) | softmax(positive, negative, neutral)]
    is_tr = emb.index <= C.SPLITS["train"][1]
    pca = PCA(n_pc, svd_solver="full").fit(cls[is_tr])
    out = pd.DataFrame(pca.transform(cls), index=emb.index, columns=[f"news_pc{i}" for i in range(n_pc)])
    out["sent_pos"], out["sent_neg"] = sent[:, 0], sent[:, 1]       # neutral = 1 - pos - neg, so dropped
    out["has_news"] = 1.0
    return out

def join_news(table, news) -> pd.DataFrame:
    """Add news columns to the table; days without news get zeros (has_news = 0)."""
    t = table.join(news, how="left")
    t[news.columns] = t[news.columns].fillna(0.0)
    return t
