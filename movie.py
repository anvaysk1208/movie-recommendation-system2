import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

movies = pd.DataFrame({
    "title": [
        "Avatar", "Titanic", "Avengers Endgame", "Iron Man", "Spider Man",
        "Batman Begins", "Interstellar", "Inception", "The Matrix", "Joker",
        "Doctor Strange", "Black Panther", "The Dark Knight", "Gravity",
        "Shutter Island", "The Martian", "Captain America", "Thor", "Tenet",
        "Guardians of the Galaxy"
    ],
    "genre": [
        "action adventure sci-fi alien planet",
        "romance drama ship love tragedy",
        "action superhero marvel adventure",
        "action superhero technology marvel",
        "action superhero marvel teenager",
        "action superhero dc dark justice",
        "sci-fi space drama time emotional",
        "sci-fi thriller dream mind mystery",
        "sci-fi action technology virtual reality",
        "crime drama thriller psychological",
        "magic superhero marvel fantasy",
        "action superhero marvel africa",
        "action crime superhero dc dark",
        "sci-fi space survival disaster",
        "mystery thriller psychological crime",
        "sci-fi space survival mars",
        "action superhero marvel patriotism",
        "action superhero marvel mythology",
        "sci-fi action time thriller",
        "action adventure sci-fi comedy marvel"
    ],
    "rating": [
        8.1, 7.9, 8.4, 7.9, 7.4,
        8.2, 8.7, 8.8, 8.7, 8.4,
        7.5, 7.3, 9.0, 7.7,
        8.2, 8.0, 7.8, 7.0, 7.3,
        8.0
    ],
    "year": [
        2009, 1997, 2019, 2008, 2002,
        2005, 2014, 2010, 1999, 2019,
        2016, 2018, 2008, 2013,
        2010, 2015, 2011, 2011, 2020,
        2014
    ]
})

movies["combined_features"] = (
    movies["title"] + " " +
    movies["genre"] + " " +
    movies["rating"].astype(str) + " " +
    movies["year"].astype(str)
)

vectorizer = TfidfVectorizer(stop_words="english")
movie_vectors = vectorizer.fit_transform(movies["combined_features"])
similarity = cosine_similarity(movie_vectors)

def recommend(movie_title, top_n=5):
    movie_index = movies[movies["title"] == movie_title].index[0]
    scores = list(enumerate(similarity[movie_index]))
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:top_n + 1]

    recommended_movies = []
    for index, score in sorted_scores:
        recommended_movies.append({
            "Movie": movies.iloc[index]["title"],
            "Genre": movies.iloc[index]["genre"],
            "Rating": movies.iloc[index]["rating"],
            "Year": movies.iloc[index]["year"],
            "Similarity Score": round(score * 100, 2)
        })

    return pd.DataFrame(recommended_movies)

st.markdown(
    """
    <h1 style='text-align:center;'>🎬 Movie Recommendation System</h1>
    <p style='text-align:center; font-size:18px;'>
    Get smart movie suggestions using Machine Learning and Similarity Analysis
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Movies", len(movies))

with col2:
    st.metric("ML Technique", "TF-IDF")

with col3:
    st.metric("Algorithm", "Cosine Similarity")

st.divider()

selected_movie = st.selectbox(
    "Select a movie you like:",
    movies["title"]
)

number = st.slider(
    "Number of recommendations:",
    min_value=3,
    max_value=10,
    value=5
)

if st.button("Recommend Movies"):
    result = recommend(selected_movie, number)

    st.success(f"Top recommendations similar to {selected_movie}")

    for i, row in result.iterrows():
        st.markdown(
            f"""
            <div style="
                padding:15px;
                margin:10px 0;
                border-radius:12px;
                background-color:#1e1e1e;
                border:1px solid #444;
            ">
                <h3>🎥 {row['Movie']}</h3>
                <p><b>Genre:</b> {row['Genre']}</p>
                <p><b>Rating:</b> ⭐ {row['Rating']}</p>
                <p><b>Year:</b> {row['Year']}</p>
                <p><b>Similarity Score:</b> {row['Similarity Score']}%</p>
            </div>
            """,
            unsafe_allow_html=True
        )

st.divider()

st.subheader("Movie Dataset Preview")
st.dataframe(movies[["title", "genre", "rating", "year"]])