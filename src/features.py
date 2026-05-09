from sklearn.feature_extraction.text import TfidfVectorizer


def get_tfidf():
    return TfidfVectorizer(
        ngram_range=(1, 2),   # unigram + bigram
        max_features=10000,
        stop_words='english'     # limit features
    )


def extract_additional_features(df):
    df['word_count'] = df['clean_text'].apply(lambda x: len(x.split()))
    df['char_count'] = df['clean_text'].apply(len)
    df['avg_word_length'] = df['char_count'] / (df['word_count'] + 1)

    return df