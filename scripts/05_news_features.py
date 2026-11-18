"""Compress daily FinBERT embeddings into model features -> data/processed/news_features.parquet (small, committed)."""
import pandas as pd
from dl_fin import config as C
from dl_fin.features.news import build_news_features

news = build_news_features(pd.read_parquet(C.PROCESSED / "news_emb.parquet"))
news.to_parquet(C.PROCESSED / "news_features.parquet")
print(news.shape, news.index.min().date(), "->", news.index.max().date())
