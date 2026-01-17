import requests
import re
import pandas as pd

def fetch_gutenberg_text(book_id):

    url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
    response = requests.get(url)
    if response.status_code == 200:
        raw_text = response.text

        start_marker = "*** START OF THE PROJECT GUTENBERG"
        end_marker = "*** END OF THE PROJECT GUTENBERG"
        
        start_pos = raw_text.find(start_marker)
        actual_start = raw_text.find("\n", start_pos) + 1 if start_pos != -1 else 0
        end_pos = raw_text.find(end_marker)
        
        return raw_text[actual_start:end_pos].strip()
    return None

# Author -> List of Gutenberg IDs
novel_metadata = {
    "H.G. Wells": [36, 64, 159],          # War of Worlds, Time Machine, Dr. Moreau
    "Jules Verne": [62, 164],             # Journey to Center of Earth, 20000 Leagues
    "Mary Shelley": [84],                 # Frankenstein
    "Kurt Vonnegut": [21279, 30240],      # 2 B R 0 2 B, The Big Trip Up Yonder
    "Isaac Asimov": [31547, 68377, 76871, 77254], # Youth, Let's Get Together, The Magnificent Posession, Everest
    "Cory Doctorow": [30142] # Little Brother
}

full_data = []

print("Pulling books")
for author, ids in novel_metadata.items():
    for bid in ids:
        text = fetch_gutenberg_text(bid)
        if text:
            # split long books into 5000-word chunks for more training samples
            words = text.split()
            chunks = [" ".join(words[i:i+5000]) for i in range(0, len(words), 5000)]
            for chunk in chunks:
                if len(chunk.split()) > 1000:
                    full_data.append({"text": chunk, "author": author, "book_id": bid})

df = pd.DataFrame(full_data)
print(f"Success: {len(df)} samples created for {df['author'].nunique()} authors")

import spacy
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from scipy.cluster.hierarchy import dendrogram, linkage

nlp = spacy.load("en_core_web_sm", disable=["ner"])

def get_stylometric_features(text):
    # Extract linguistic features
    doc = nlp(text)
    
    # Filter for alpha tokens (words)
    words = [token for token in doc if token.is_alpha]
    sentences = list(doc.sents)
    
    # Feature dictionary
    features = {
        'avg_sent_len': len(words) / len(sentences) if len(sentences) > 0 else 0,
        'lexical_diversity': len(set([t.lemma_.lower() for t in words])) / len(words) if len(words) > 0 else 0,
        'avg_word_len': np.mean([len(t.text) for t in words]) if words else 0,
        'stopword_ratio': sum(1 for t in doc if t.is_stop) / len(doc),
        'comma_density': sum(1 for t in doc if t.text == ',') / len(doc),
    }
    
    # count frequencies of adjectives, verbs, and pronouns
    pos_counts = doc.count_by(spacy.attrs.POS)
    total_tokens = len(doc)
    
    # spacy.symbols contains the integer IDs for tags like ADJ, VERB, PRON
    features['adj_ratio'] = pos_counts.get(spacy.symbols.ADJ, 0) / total_tokens
    features['verb_ratio'] = pos_counts.get(spacy.symbols.VERB, 0) / total_tokens
    features['pronoun_ratio'] = pos_counts.get(spacy.symbols.PRON, 0) / total_tokens
    
    return features

print("Extracting")
X_style = pd.DataFrame(df['text'].apply(get_stylometric_features).tolist())
y = df['author']

# Plot Dendrogram
# Use Most Frequent Words (burrows')
vectorizer = CountVectorizer(max_features=50, stop_words='english')
X_mfw = vectorizer.fit_transform(df['text']).toarray()
X_mfw_norm = StandardScaler().fit_transform(X_mfw) # Computing Z-scores

linked = linkage(X_mfw_norm, 'ward')
plt.figure(figsize=(12, 7))
dendrogram(linked, labels=df['author'].values, leaf_rotation=90, leaf_font_size=10)
plt.title("Stylistic Dendrogram: Hierarchical Clustering of Sci-Fi Authors")
plt.tight_layout()
plt.show()

# t-SNE
tsne = TSNE(n_components=2, perplexity=10, random_state=42)
X_embedded = tsne.fit_transform(StandardScaler().fit_transform(X_style))

plt.figure(figsize=(10, 8))
sns.scatterplot(x=X_embedded[:,0], y=X_embedded[:,1], hue=y, style=y, s=150, palette='viridis')
plt.title("t-SNE Visualization: The Stylistic Clusters of Sci-Fi Authors")
plt.legend(bbox_to_anchor=(1.05, 1), loc=2)
plt.show()

# Classifying and feature importance
X_train, X_test, y_train, y_test = train_test_split(X_style, y, test_size=0.2, random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Plotting Feature Importance
importances = pd.Series(rf.feature_importances_, index=X_style.columns).sort_values()
plt.figure(figsize=(10, 6))
importances.plot(kind='barh', color='midnightblue')
plt.title("Feature Importance: What Defines Each Author's Style?")
plt.xlabel("Gini Importance")
plt.show()

print("\n Final Performance Report")
print(classification_report(y_test, rf.predict(X_test)))

from sklearn.decomposition import LatentDirichletAllocation

era_map = {
    "Mary Shelley": "19th Century",
    "Jules Verne": "19th Century",
    "H.G. Wells": "19th Century",
    "Isaac Asimov": "20th Century",
    "Kurt Vonnegut": "20th Century",
    "Cory Doctorow": "21st Century"
}
df['era'] = df['author'].map(era_map)

# Data Prep - use CountVectorizer since LDA takes raw counts, not TF-IDF
vectorizer = CountVectorizer(max_df=0.9, min_df=2, stop_words='english')
dtm = vectorizer.fit_transform(df['text'])

# Run LDA (Topic Modeling)
lda = LatentDirichletAllocation(n_components=5, random_state=42)
lda.fit(dtm)

# Topic Prominence per Era
topic_results = lda.transform(dtm)
df['dominant_topic'] = topic_results.argmax(axis=1)

# Visualize which topics are more common in which century
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='era', hue='dominant_topic', palette='magma')
plt.title("Evolution of Science Fiction Themes Across Eras")
plt.xlabel("Historical Era")
plt.ylabel("Number of Text Chunks")
plt.legend(title="Topic ID", bbox_to_anchor=(1.05, 1), loc=2)
plt.show()

# Print top words for each topic to identify what they represent
words = vectorizer.get_feature_names_out()
for i, topic in enumerate(lda.components_):
    print(f"Topic #{i}:", [words[idx] for idx in topic.argsort()[-10:]])

# noise words from topic 3
custom_stop_words = ['ll', 've', 'don', 'didn', 'really', 'got', 'going', 'think', 'right', 'said']

from sklearn.feature_extraction import text
final_stop_words = text.ENGLISH_STOP_WORDS.union(custom_stop_words)

# need igher min_df - ignore words that only appear in a few chunks
# change max_df - ignore words that appear in almost every chunk ("people" etc.)
vectorizer = CountVectorizer(
    max_df=0.7, 
    min_df=5, 
    stop_words=list(final_stop_words),
    token_pattern=r'(?u)\b[a-zA-Z]{3,}\b' # ignore words shorter than 3 letters (ll, ve)
)

dtm = vectorizer.fit_transform(df['text'])
lda = LatentDirichletAllocation(n_components=5, random_state=42)
lda.fit(dtm)

# Topic Prominence per Era
topic_results = lda.transform(dtm)
df['dominant_topic'] = topic_results.argmax(axis=1)

# Visualize which topics are more common in which century
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='era', hue='dominant_topic', palette='magma')
plt.title("Evolution of Science Fiction Themes Across Eras")
plt.xlabel("Historical Era")
plt.ylabel("Number of Text Chunks")
plt.legend(title="Topic ID", bbox_to_anchor=(1.05, 1), loc=2)
plt.show()

# Print top words for each topic to identify what they represent
words = vectorizer.get_feature_names_out()
for i, topic in enumerate(lda.components_):
    print(f"Topic #{i}:", [words[idx] for idx in topic.argsort()[-10:]])
